set -e
sudo apt-get update -qq && sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq openjdk-17-jre-headless >/dev/null
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH=$HOME/.local/bin:$PATH
cd ~/reddit-nlp-ml
uv venv -q -p 3.11 .venv
uv pip install -q -p .venv/bin/python --index-url https://download.pytorch.org/whl/cpu torch
uv pip install -q -p .venv/bin/python "pyspark==4.0.3" pandas pyarrow scikit-learn statsmodels scipy matplotlib transformers ipykernel nbconvert nbclient jupyter
echo SETUP_DONE
