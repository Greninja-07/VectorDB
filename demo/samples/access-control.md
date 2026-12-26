# Access control

Grant each service account the narrowest permissions necessary for its task. A reporting job can read the analytics replica without permission to change production data.

Rotate credentials when a teammate leaves or a secret is exposed. Remove the old key after confirming that all clients have switched to the replacement. Record the rotation in the audit log.
