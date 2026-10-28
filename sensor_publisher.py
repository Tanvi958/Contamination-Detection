"""Simulated sensor gateway: publishes one cooling-water reading per interval over MQTT.

    python sensor_publisher.py                    # one reading (5 simulated minutes) every second
    python sensor_publisher.py --interval 0.2     # faster
    python sensor_publisher.py --event 3          # start 6 h before the 3rd test-period event

It replays the unseen 60-day test segment of the simulator.  A real deployment replaces this
script with the plant's sensor gateway, which publishes the same JSON message to the same topic:
    {"ts": "2026-06-30T00:05:00", "temp": 29.9, "ph": 7.99, "cond": 1868, "do": 7.4,
     "frc": 0.62, "turb": 1.1, "inhib": 4.8}

It also listens on the control topic, so the dashboard can inject a contamination event:
    {"cmd": "inject", "type": "biofouling", "severity": 1.5, "ramp_hours": 3}
    {"cmd": "clear"} | {"cmd": "pause"} | {"cmd": "resume"} | {"cmd": "interval", "seconds": 0.5}
    {"cmd": "jump", "event": 3}
"""
import argparse
import json
import os
import threading
import time

import pandas as pd
import paho.mqtt.client as mqtt

from wq_model.cwqi import SENSORS
from wq_model.simulator import EVENT_TYPES, apply_event
from wq_system import config


class Gateway:
    def __init__(self, interval, device):
        df = pd.read_csv(os.path.join(config.MODEL_DIR, "demo_stream.csv"), index_col=0, parse_dates=True)
        df["event_type"] = df["event_type"].fillna("none")
        self.df, self.device, self.interval = df, device, interval
        self.events = [i for i in range(1, len(df))
                       if df["event_type"].iat[i] != "none" and df["event_type"].iat[i - 1] == "none"]
        self.pos, self.paused, self.injection = 0, False, None
        self.lock = threading.Lock()

    def jump_to_event(self, k):
        self.pos = max(0, self.events[k - 1] - 72)
        self.injection = None

    def on_control(self, client, _, msg):
        try:
            cmd = json.loads(msg.payload)
            with self.lock:
                if cmd["cmd"] == "inject" and cmd["type"] in EVENT_TYPES:
                    self.injection = dict(type=cmd["type"], severity=float(cmd.get("severity", 1.5)),
                                          ramp=max(1, int(float(cmd.get("ramp_hours", 3)) * 12)), start=self.pos)
                elif cmd["cmd"] == "clear":
                    self.injection = None
                elif cmd["cmd"] in ("pause", "resume"):
                    self.paused = cmd["cmd"] == "pause"
                elif cmd["cmd"] == "interval":
                    self.interval = max(0.05, float(cmd["seconds"]))
                elif cmd["cmd"] == "jump":
                    self.jump_to_event(int(cmd["event"]))
                else:
                    return
            print("control:", cmd, flush=True)
            self.publish_status(client)
        except Exception as exc:
            print("bad control message:", exc, flush=True)

    def publish_status(self, client):
        status = dict(position=self.pos, total=len(self.df), paused=self.paused, interval=self.interval,
                      injection=self.injection, events=len(self.events))
        client.publish(config.topic("status", self.device), json.dumps(status), qos=1, retain=True)

    def next_message(self):
        with self.lock:
            i = self.pos % len(self.df)
            row = self.df.iloc[i]
            values = row[SENSORS].to_dict()
            truth = float(row["cwqi_true"])
            inj = self.injection
            if inj and self.pos >= inj["start"]:
                ramp = min(1.0, (self.pos - inj["start"] + 1) / inj["ramp"])
                values = apply_event(values, inj["type"], inj["severity"] * ramp)
                truth = None                                     # unknown once we modify the water
            self.pos += 1
        msg = {"ts": self.df.index[i].isoformat(), "device": self.device}
        msg.update({s: (None if pd.isna(v) else round(float(v), 4)) for s, v in values.items()})
        msg["cwqi_true"] = truth                                 # simulation only, used to draw the grey line
        return msg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--interval", type=float, default=1.0, help="seconds between readings")
    ap.add_argument("--event", type=int, default=0, help="start 6 h before this test-period event (1-20)")
    ap.add_argument("--device", default=config.DEVICE)
    args = ap.parse_args()

    gw = Gateway(args.interval, args.device)
    if args.event:
        gw.jump_to_event(args.event)

    def on_connect(c, *_):
        c.subscribe(config.topic("control", args.device), qos=1)
        gw.publish_status(c)

    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=f"sensor-gateway-{args.device}")
    client.on_connect = on_connect
    client.message_callback_add(config.topic("control", args.device), gw.on_control)
    while True:
        try:
            client.connect(config.MQTT_HOST, config.MQTT_PORT, keepalive=30)
            break
        except OSError:
            print(f"Waiting for the MQTT broker at {config.MQTT_HOST}:{config.MQTT_PORT} ...", flush=True)
            time.sleep(2)
    client.loop_start()
    print(f"Publishing to {config.topic('readings', args.device)} every {args.interval} s", flush=True)
    while True:
        if gw.paused:
            time.sleep(0.2)
            continue
        msg = gw.next_message()
        client.publish(config.topic("readings", args.device), json.dumps(msg), qos=1)
        if gw.pos % 12 == 0:
            gw.publish_status(client)
        time.sleep(gw.interval)


if __name__ == "__main__":
    main()
