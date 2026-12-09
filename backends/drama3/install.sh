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
