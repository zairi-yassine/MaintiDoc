"""Je lie l'approbation humaine au contenu exact du ticket."""

import hashlib
import hmac
import os


def approval_token(equipment_id: str, title: str, description: str) -> str:
    # Je garde un secret local de démonstration ; en production, il vient de l'environnement.
    secret = os.getenv("MAINTIDOC_APPROVAL_SECRET", "maintidoc-demo-secret")
    payload = f"{equipment_id}\n{title}\n{description}".encode()
    return hmac.new(secret.encode(), payload, hashlib.sha256).hexdigest()


def valid_approval_token(equipment_id: str, title: str, description: str, token: str) -> bool:
    expected = approval_token(equipment_id, title, description)
    return hmac.compare_digest(expected, token or "")
