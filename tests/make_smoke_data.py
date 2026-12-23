"""Write a tiny synthetic dataset with CICIoMT2024's real file names, folder
layout and 45-feature schema, for smoke-testing the pipeline only.

Used by "python run_all.py --quick". Refuses to run without IOMT_WORKDIR, so the
synthetic files can never land in the real data folder.
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config

FEATURES = ["Header_Length", "Protocol Type", "Duration", "Rate", "Srate", "Drate",
            "fin_flag_number", "syn_flag_number", "rst_flag_number", "psh_flag_number",
            "ack_flag_number", "ece_flag_number", "cwr_flag_number", "ack_count",
            "syn_count", "fin_count", "rst_count", "HTTP", "HTTPS", "DNS", "Telnet",
            "SMTP", "SSH", "IRC", "TCP", "UDP", "DHCP", "ARP", "ICMP", "IGMP", "IPv",
            "LLC", "Tot sum", "Min", "Max", "AVG", "Std", "Tot size", "IAT", "Number",
            "Magnitue", "Radius", "Covariance", "Variance", "Weight"]

FILES = {  # label -> file stem(s) as named in the real release
    "Benign": ["Benign"], "ARP_Spoofing": ["ARP_Spoofing"],
    "MQTT-DDoS-Connect_Flood": ["MQTT-DDoS-Connect_Flood"],
    "MQTT-DDoS-Publish_Flood": ["MQTT-DDoS-Publish_Flood"],
    "MQTT-DoS-Connect_Flood": ["MQTT-DoS-Connect_Flood"],
    "MQTT-DoS-Publish_Flood": ["MQTT-DoS-Publish_Flood"],
    "MQTT-Malformed_Data": ["MQTT-Malformed_Data"],
    "Recon-OS_Scan": ["Recon-OS_Scan"], "Recon-Ping_Sweep": ["Recon-Ping_Sweep"],
    "Recon-Port_Scan": ["Recon-Port_Scan"], "Recon-VulScan": ["Recon-VulScan"],
    "DDoS-ICMP": ["TCP_IP-DDoS-ICMP1", "TCP_IP-DDoS-ICMP2"],
    "DDoS-SYN": ["TCP_IP-DDoS-SYN1"], "DDoS-TCP": ["TCP_IP-DDoS-TCP1"],
    "DDoS-UDP": ["TCP_IP-DDoS-UDP1", "TCP_IP-DDoS-UDP2"],
    "DoS-ICMP": ["TCP_IP-DoS-ICMP1"], "DoS-SYN": ["TCP_IP-DoS-SYN1"],
    "DoS-TCP": ["TCP_IP-DoS-TCP1"], "DoS-UDP": ["TCP_IP-DoS-UDP1"],
}


def main() -> None:
    if not os.environ.get("IOMT_WORKDIR"):
        raise SystemExit("Run this through: python run_all.py --quick")
    rng = np.random.default_rng(0)
    centres = {lab: rng.uniform(0, 1, len(FEATURES)) for lab in FILES}
    for split, n in (("train", 600), ("test", 150)):
        out = config.DATA_RAW / split
        out.mkdir(parents=True, exist_ok=True)
        for lab, stems in FILES.items():
            for stem in stems:
                rows = n // 5 if lab in ("Recon-Ping_Sweep", "MQTT-Malformed_Data") else n
                X = centres[lab] + rng.normal(0, 0.25, (rows, len(FEATURES)))
                pd.DataFrame(X, columns=FEATURES).to_csv(out / f"{stem}_{split}.pcap.csv", index=False)
    print("smoke data written to", config.DATA_RAW)


if __name__ == "__main__":
    main()
