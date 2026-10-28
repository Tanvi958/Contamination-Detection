"""Ingestion service: MQTT subscriber -> database -> models -> alerts.

    python ingest_service.py

Every reading published on datacenter/cooling/<device>/readings is stored, assessed by
all models (hybrid CWQI + SHAP, forecast, Isolation Forest, risk fusion), and the result
is stored and published on datacenter/cooling/<device>/assessment.  A level change or a
burst of anomalies sends a notification on every configured channel.

Send {"cmd": "forecaster", "name": "xgb"} (or "lstm") on the control topic to switch forecaster.
"""
import json
import queue
import time

import paho.mqtt.client as mqtt

from wq_system import config
from wq_system.processor import Processor

WILDCARD = f"{config.TOPIC_ROOT}/+/"


def main():
    print("Loading the trained models ...", flush=True)
    proc = Processor()
    print(f"Database: {proc.store.engine.url.render_as_string(hide_password=True)}"
          f"{'  + InfluxDB ' + config.INFLUX_URL if config.INFLUX_URL else ''}", flush=True)
    print(f"Notification channels: {', '.join(proc.notifier.channels)}", flush=True)
    print(f"Forecaster: {proc.forecaster}", flush=True)
    inbox = queue.Queue()

    def on_connect(client, *_):
        client.subscribe(WILDCARD + "readings", qos=1)
        client.subscribe(WILDCARD + "control", qos=1)
        print("Subscribed to", WILDCARD + "readings", flush=True)

    def on_message(client, _, msg):
        inbox.put((msg.topic, msg.payload))

    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id="ingest-service")
    client.on_connect, client.on_message = on_connect, on_message
    while True:
        try:
            client.connect(config.MQTT_HOST, config.MQTT_PORT, keepalive=30)
            break
        except OSError:
            print(f"Waiting for the MQTT broker at {config.MQTT_HOST}:{config.MQTT_PORT} ...", flush=True)
            time.sleep(2)
    client.loop_start()

    n, t0 = 0, time.time()
    while True:
        topic, payload = inbox.get()
        device, kind = topic.split("/")[-2:]
        try:
            data = json.loads(payload)
            if kind == "control":
                if data.get("cmd") == "forecaster":
                    proc.set_forecaster(data["name"])
                    print("Forecaster switched to", proc.forecaster, flush=True)
                continue
            res = proc.process(data, device)
        except Exception as exc:
            print(f"Rejected message on {topic}: {exc}", flush=True)
            continue
        out = {k: v for k, v in res.items() if k != "attribution"}
        out.update(ts=data.get("ts"), attribution=res["attribution"])
        client.publish(config.topic("assessment", device), json.dumps(out, default=float), qos=0)
        n += 1
        if n % 50 == 0:
            print(f"{n} readings processed ({n / (time.time() - t0):.1f}/s), latest level {res['level']}",
                  flush=True)


if __name__ == "__main__":
    main()
