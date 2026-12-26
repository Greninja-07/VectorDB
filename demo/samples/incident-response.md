# Incident response handbook

## Stabilize the service

If a release causes errors, pause the rollout and restore the last healthy version. Route traffic away from affected instances. Check error rates and response times before resuming deployment. Record the time of each intervention in the incident log.

## Coordinate the response

The incident lead delegates investigation to an engineer and assigns a separate person to customer updates. Publish a short status report every fifteen minutes, even if the cause remains unknown. Keep speculation out of public communications.

## After recovery

Within two days, write a blameless review. Include the timeline, the conditions that allowed the failure, and one owner for each corrective action. Verify the fix by reproducing the original failure in staging.
