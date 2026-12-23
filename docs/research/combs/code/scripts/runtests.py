import sys, pytest, overtone.models as om
om.__path__.append("/Users/thijs/Projects/overtone/docs/research/combs/code")
sys.exit(pytest.main(["-q", "-p", "no:cacheprovider", "/Users/thijs/Projects/overtone/docs/research/combs/code/comb/tests"]))
