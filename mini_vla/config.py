import yaml

GLOABL_CONFIG = None

def load_config(config_path):
    global GLOABL_CONFIG
    if GLOABL_CONFIG:
        return GLOABL_CONFIG
    with open(config_path, "r") as f:
        GLOABL_CONFIG = yaml.safe_load(f)
    return GLOABL_CONFIG

if __name__ == "__main__":
    config = load_config("config.yaml")
    print(config)