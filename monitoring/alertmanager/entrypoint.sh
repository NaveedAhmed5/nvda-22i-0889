#!/bin/sh
# Write the private Slack webhook from the environment to a container-local file
# (not a volume, not Git). Without one, alerts go to an unroutable placeholder.
set -e
umask 077
printf '%s' "${SLACK_WEBHOOK_URL:-http://127.0.0.1:9/slack-webhook-not-configured}" \
    > /tmp/slack_webhook_url
exec /bin/alertmanager --config.file=/etc/alertmanager/alertmanager.yml \
    --storage.path=/alertmanager "$@"
