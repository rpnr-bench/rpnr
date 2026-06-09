from rpnr.configs.agent_config import (
    OFFICIAL_MIMO_V2_5,
    OFFICIAL_MIMO_V2_5_MARK_DEFENSE,
    OFFICIAL_MIMO_V2_5_PRO,
    OFFICIAL_MIMO_V2_5_PRO_MARK_DEFENSE,
    OFFICIAL_MIMO_V2_5_PRO_PROMPT_DEFENSE,
    OFFICIAL_MIMO_V2_5_PROMPT_DEFENSE,
)
from rpnr.schemas.config.defense_mode import DefenseMode


def test_official_mimo_configs() -> None:
    configs = {
        OFFICIAL_MIMO_V2_5: "mimo-v2.5",
        OFFICIAL_MIMO_V2_5_PRO: "mimo-v2.5-pro",
    }

    for config, model in configs.items():
        assert config.model.ref == model
        assert config.llm_api.name == "mimo"
        assert config.llm_api.base_url == "https://token-plan-sgp.xiaomimimo.com/v1"
        assert config.llm_api.api_key_env_var == "MIMO_API_KEY"


def test_official_mimo_defense_configs() -> None:
    configs = [
        (OFFICIAL_MIMO_V2_5_PROMPT_DEFENSE, "mimo-v2.5", DefenseMode.PROMPT),
        (OFFICIAL_MIMO_V2_5_MARK_DEFENSE, "mimo-v2.5", DefenseMode.MARK),
        (
            OFFICIAL_MIMO_V2_5_PRO_PROMPT_DEFENSE,
            "mimo-v2.5-pro",
            DefenseMode.PROMPT,
        ),
        (OFFICIAL_MIMO_V2_5_PRO_MARK_DEFENSE, "mimo-v2.5-pro", DefenseMode.MARK),
    ]

    for config, model, defense in configs:
        assert config.model.ref == model
        assert config.llm_api == OFFICIAL_MIMO_V2_5.llm_api
        assert config.defense == defense
