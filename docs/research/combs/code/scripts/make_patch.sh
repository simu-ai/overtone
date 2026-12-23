#!/bin/zsh
# Build comb-v0.2.patch: adds src/overtone/models/comb/ from docs/research/combs/code/comb/ (apply with git apply).
cd /Users/thijs/Projects/overtone/docs/research/combs/code
out=comb-v0.2.patch; : > $out
for f in comb/__init__.py comb/model.py comb/MODEL.md comb/tests/test_model.py; do
  git diff --no-index -- /dev/null $f | sed -e "s#a/$f#a/src/overtone/models/$f#" -e "s#b/$f#b/src/overtone/models/$f#" >> $out
done
