#!/bin/bash
set -e

backend_dir=$(dirname "$0")
if [ -d "$backend_dir/common" ]; then
    source "$backend_dir/common/libbackend.sh"
else
    source "$backend_dir/../common/libbackend.sh"
fi

# SGLang-Omni supports Python 3.11 and 3.12 only.
PYTHON_VERSION="3.12"
PYTHON_PATCH="12"
PY_STANDALONE_TAG="20260203"
# descript-audiotools pins protobuf<3.20, which SGLang-Omni overrides in its own project file; a URL install does not read it.
EXTRA_PIP_INSTALL_FLAGS="--override $backend_dir/overrides.txt"

installRequirements

# SGLang-Omni rejects every speaker tag but 0, although the model takes up to 16 speakers, so we let all of them through.
request="$(python -c 'import sglang_omni, os; print(os.path.dirname(sglang_omni.__file__))')/models/fishaudio_drama3/speech_request.py"
sed -i 's/if speaker_tag.group(1) in SPEAKER_IDS - {"0"}/if speaker_tag.group(1) not in SPEAKER_IDS/' "$request"
grep -q 'if speaker_tag.group(1) not in SPEAKER_IDS' "$request"

# LocalAI unpacks the image into another folder than the build's, so console scripts find their Python next to themselves.
python - "$backend_dir/venv/bin" <<'EOF'
import os, sys
header = "#!/bin/sh\n'''exec' \"$(dirname -- \"$(realpath -- \"$0\")\")\"/python \"$0\" \"$@\"\n' '''\n"
for entry in os.scandir(sys.argv[1]):
    if entry.is_file(follow_symlinks=False):
        with open(entry.path, "rb") as script:
            first, rest = script.readline(), script.read()
        if first.startswith(b"#!") and b"/venv/bin/python" in first:
            with open(entry.path, "wb") as script:
                script.write(header.encode() + rest)
EOF
grep -q "realpath" "$backend_dir/venv/bin/sgl-omni"

# The pip CUDA 13 toolkit lacks the lib64 folder and unversioned libcudart.so that SGLang links its kernels against.
cuda="$(python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')/nvidia/cu13"
ln -sfn lib "$cuda/lib64"
ln -sf libcudart.so.13 "$cuda/lib/libcudart.so"
