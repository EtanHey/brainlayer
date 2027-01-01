"""Provider token families the scrubber must redact.

Synthetic tokens are assembled from obviously fake characters; none is a real
credential. Groq, Tailscale and Vercel were missing; Anthropic and Slack were
already covered and are pinned here so a pattern edit cannot drop them.
"""

from __future__ import annotations

import pytest

from brainlayer.pipeline.secret_scrub import provider_tokens, scrub_secrets

FAMILIES = {
    "elevenlabs": ("elevenlabs", "sk_" + "ba71dce2" * 6),
    "firecrawl": ("firecrawl", "fc-" + "ba71dce2" * 4),
    "huggingface": ("huggingface", "hf_" + "aB3d" * 8 + "eF"),
    "npm": ("npm", "npm_" + "aB3d" * 9),
    "linear": ("linear", "lin_api_" + "aB3d" * 10),
    "perplexity": ("perplexity", "pplx-" + "aB3d" * 12),
    "xai": ("xai", "xai-" + "aB3d" * 20),
    "replicate": ("replicate", "r8_" + "aB3d" * 9 + "e"),
    "notion-current": ("notion", "ntn_" + "0" * 46),
    "notion-legacy": ("notion", "secret_" + "a" * 43),
    "groq": ("groq", "gsk_" + "0" * 52),
    "anthropic": ("anthropic", "sk-ant-api03-" + "0" * 40),
    "slack": ("slack", "xoxb-" + "0" * 12 + "-" + "0" * 13 + "-" + "0" * 24),
    "tailscale-auth": ("tailscale", "tskey-auth-" + "k000000CNTRL" + "-" + "0" * 32),
    "tailscale-api": ("tailscale", "tskey-api-" + "k000000CNTRL" + "-" + "0" * 32),
    "tailscale-client": ("tailscale", "tskey-client-" + "k000000CNTRL" + "-" + "0" * 32),
    "vercel-vck": ("vercel", "vck_" + "0" * 40),
    "vercel-vcp": ("vercel", "vcp_" + "0" * 40),
    "vercel-vci": ("vercel", "vci_" + "0" * 40),
    "google-oauth-access": ("google_oauth_access", "ya29." + "0" * 40),
    "google-oauth-refresh": ("google_oauth_refresh", "1//0" + "0" * 40),
    "google-client-secret": ("google_client_secret", "GOCSPX-" + "0" * 28),
    "telegram-bot": ("telegram_bot", "0123456789:" + "A" * 35),
}


@pytest.mark.parametrize("family", sorted(FAMILIES))
def test_token_family_is_redacted_with_its_provider(family):
    provider, token = FAMILIES[family]

    result = scrub_secrets(f"export KEY_FOR_TEST {token} # rotated")

    assert token not in result.text
    assert f"[REDACTED:{provider}]" in result.text
    assert [redaction.provider for redaction in result.redactions] == [provider]
    assert provider_tokens(token) == scrub_secrets(token).redactions


@pytest.mark.parametrize(
    "prose",
    [
        "the ts" + "key-auth-keys-are-rotated-weekly runbook",
        "gsk_ prefixes mark Groq keys",
        "ntn_ and secret_ are prefixes",
        "def secret_scrub_redacts_long_assignments(): ...",
        "vck_ is a Vercel prefix",
        "the word ya29 describes a token prefix",
        "ya29.short and GOCSPX-short are examples of prefixes",
        "https://example.invalid/1//notes is a URL path fragment",
        "row 0123456789:00000000-0000-0000-0000-000000000000 is a number and a UUID",
    ],
)
def test_family_prefixes_in_prose_are_not_redacted(prose):
    result = scrub_secrets(prose)

    assert result.text == prose
    assert result.redactions == []
