# Shared helpers for the per-model environment setup scripts.
# Usage: source scripts/env/common.sh
set -euo pipefail
QBD_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
THIRD_PARTY="$QBD_ROOT/third_party"
mkdir -p "$THIRD_PARTY"

# clone_pinned <url> <dir> <commit>
clone_pinned() {
  local url="$1" dir="$2" commit="$3"
  if [ ! -d "$THIRD_PARTY/$dir/.git" ]; then
    git clone "$url" "$THIRD_PARTY/$dir"
  fi
  git -C "$THIRD_PARTY/$dir" fetch --depth 50 origin "$commit" 2>/dev/null || git -C "$THIRD_PARTY/$dir" fetch origin
  git -C "$THIRD_PARTY/$dir" checkout -q "$commit"
  echo "  $dir @ $commit"
}

# conda_env <name> <python-version>
conda_env() {
  local name="$1" py="$2"
  if ! conda env list | awk '{print $1}' | grep -qx "$name"; then
    conda create -y -n "$name" "python=$py"
  fi
  echo "  conda env: $name (python $py)"
}

# run <env> <command...>   -- run a command inside a conda env
run() { local env="$1"; shift; conda run --no-capture-output -n "$env" "$@"; }

# install_qbdvla <env>  -- install this package (no heavy deps)
install_qbdvla() { run "$1" python -m pip install -e "$QBD_ROOT"; }

# LIBERO needs ~/.libero/config.yaml; create it non-interactively (its __init__ prompts otherwise)
write_libero_config() {
  local libero_pkg="$1"
  mkdir -p "$HOME/.libero"
  if [ ! -f "$HOME/.libero/config.yaml" ]; then
    cat > "$HOME/.libero/config.yaml" <<YAML
benchmark_root: $libero_pkg
bddl_files: $libero_pkg/bddl_files
init_states: $libero_pkg/init_files
datasets: $libero_pkg/../datasets
assets: $libero_pkg/assets
YAML
    echo "  wrote ~/.libero/config.yaml -> $libero_pkg"
  fi
}
