from rpnr.configs.agent_config import OFFICIAL_MIMO_V2_5, OFFICIAL_MIMO_V2_5_PRO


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
