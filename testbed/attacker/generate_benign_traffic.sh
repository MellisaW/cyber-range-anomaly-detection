#!/usr/bin/env bash
# generate_benign_traffic.sh
#
# Generates varied legitimate traffic across the isolated cyber range.
#
# Usage:
#   bash generate_benign_traffic.sh [duration_seconds] [min_sleep] [max_sleep]
#
# Example:
#   bash generate_benign_traffic.sh 3600 3 12
#
# Traffic includes HTTP, SSH, FTP, SMB, ICMP, and mixed/bursty
# legitimate activity with randomized timing.

DURATION="${1:-1800}"
SLEEP_MIN="${2:-3}"
SLEEP_MAX="${3:-12}"

METASPLOITABLE_IP="192.168.205.20"
WINDOWS_IP="192.168.205.30"
DVWA_IP="192.168.205.40"

MSF_USER="msfadmin"
MSF_PASS="msfadmin"

end_time=$(( $(date +%s) + DURATION ))
count=0

random_sleep() {
    sleep "$(( RANDOM % (SLEEP_MAX - SLEEP_MIN + 1) + SLEEP_MIN ))"
}

echo "Generating benign traffic for ${DURATION}s..."
echo "Targets:"
echo "  Metasploitable2: ${METASPLOITABLE_IP}"
echo "  Windows 10:      ${WINDOWS_IP}"
echo "  DVWA/Debian:     ${DVWA_IP}"
echo

while [ "$(date +%s)" -lt "$end_time" ]; do

    action=$(( RANDOM % 8 ))

    case $action in

        0)
            # HTTP browsing: DVWA homepage
            curl -s -o /dev/null \
                "http://${DVWA_IP}/" \
                && echo "[$(date +%T)] HTTP GET DVWA /"
            ;;

        1)
            # HTTP browsing: Metasploitable web server
            curl -s -o /dev/null \
                "http://${METASPLOITABLE_IP}/" \
                && echo "[$(date +%T)] HTTP GET Metasploitable /"
            ;;

        2)
            # Legitimate SSH session to Metasploitable
            sshpass -p "$MSF_PASS" ssh \
                -o StrictHostKeyChecking=no \
                -o HostKeyAlgorithms=+ssh-rsa \
                -o PubkeyAcceptedAlgorithms=+ssh-rsa \
                "${MSF_USER}@${METASPLOITABLE_IP}" \
                "uptime; pwd; ls" 2>/dev/null \
                && echo "[$(date +%T)] SSH session Metasploitable2"
            ;;

        3)
            # Legitimate SSH session to Debian/DVWA
            sshpass -p "$MSF_PASS" ssh \
                -o StrictHostKeyChecking=no \
                "${MSF_USER}@${DVWA_IP}" \
                "uptime; pwd; ls" 2>/dev/null \
                && echo "[$(date +%T)] SSH session Debian/DVWA"
            ;;

        4)
            # Anonymous FTP directory listing
            curl -s \
                "ftp://${METASPLOITABLE_IP}/" \
                -o /dev/null \
                && echo "[$(date +%T)] FTP listing Metasploitable2"
            ;;

        5)
            # Anonymous SMB share enumeration
            smbclient -L \
                "//${METASPLOITABLE_IP}" \
                -N \
                >/dev/null 2>&1 \
                && echo "[$(date +%T)] SMB share listing Metasploitable2"
            ;;

        6)
            # Single ICMP reachability check
            TARGET="$WINDOWS_IP"

            case $(( RANDOM % 3 )) in
                0) TARGET="$METASPLOITABLE_IP" ;;
                1) TARGET="$WINDOWS_IP" ;;
                2) TARGET="$DVWA_IP" ;;
            esac

            ping -c 1 -W 2 "$TARGET" >/dev/null 2>&1 \
                && echo "[$(date +%T)] ICMP ping ${TARGET}"
            ;;

        7)
            # Small legitimate burst:
            # several ordinary requests to different existing services.
            curl -s -o /dev/null \
                "http://${DVWA_IP}/"

            curl -s -o /dev/null \
                "http://${METASPLOITABLE_IP}/"

            ping -c 1 -W 2 "$WINDOWS_IP" >/dev/null 2>&1

            echo "[$(date +%T)] Small mixed legitimate burst"
            ;;

    esac

    count=$((count + 1))

    # Occasional longer idle period to introduce realistic inactivity.
    if (( RANDOM % 10 == 0 )); then
        sleep "$(( SLEEP_MAX + RANDOM % 10 ))"
    else
        random_sleep
    fi

done

echo
echo "Done. Generated approximately ${count} benign actions."
echo "Stop the capture and process the resulting PCAP through Zeek."
