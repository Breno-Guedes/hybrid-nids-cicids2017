class ThreatSummarizer:
    """Build a deterministic incident summary from alert data."""

    def generate_summary(self, alerts):
        if not alerts:
            return "No incidents detected in the current logging window."

        total_alerts = len(alerts)
        high_critical = sum(
            alert.get("alert_level") in {"High", "Critical", "RED", "Malicious/Attack"}
            for alert in alerts
        )
        unique_ips = list({str(alert["src_ip"]) for alert in alerts if alert.get("src_ip")})
        top_tactics = list({
            str(alert["mitre_tactics"])
            for alert in alerts
            if alert.get("mitre_tactics") and alert.get("mitre_tactics") != "None"
        })
        attack_types = list({str(alert["rule_match"]) for alert in alerts if alert.get("rule_match")})

        top_ip_str = ", ".join(unique_ips[:3]) if unique_ips else "Internal/External hosts"
        tactics_str = ", ".join(top_tactics) if top_tactics else "Network Discovery / Denial of Service"
        patterns_str = ", ".join(attack_types[:3]) if attack_types else "Suspicious Traffic Patterns"

        return (
            f"**Executive Threat Assessment**: Ingested {total_alerts} network flows with **{high_critical} high/critical incidents** "
            f"originating across {len(unique_ips)} distinct endpoint(s) ({top_ip_str}). Primary threat vectors include **{patterns_str}** "
            f"associated with MITRE ATT&CK tactics (*{tactics_str}*).\n\n"
            f"**Recommended Containment Actions**:\n"
            f"1. Implement immediate ingress rate limiting or firewall drop rules for identified attacker IPs (`{top_ip_str}`).\n"
            f"2. Inspect perimeter border routers and verify TCP SYN cookies / volumetric DoS mitigation policies.\n"
            f"3. Validate flagged incidents in the **SOC Feedback Loop** to update active learning retraining datasets."
        )
