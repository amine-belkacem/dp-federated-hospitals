import torch
from opacus.validators import ModuleValidator

from fldp.model import NUM_CLASSES, SmallCNN, count_parameters

# Parameter count worked out by hand (weights + biases, GroupNorm has 2*C):
#   conv 3->32, 3x3   : 3*32*9  + 32 =    896
#   GroupNorm(32)     :           64 =     64
#   conv 32->64, 3x3  : 32*64*9 + 64 = 18 496
#   GroupNorm(64)     :          128 =    128
#   conv 64->64, 3x3  : 64*64*9 + 64 = 36 928
#   GroupNorm(64)     :          128 =    128
#   linear 64->8      : 64*8    +  8 =    520
#   total                            = 57 160
EXPECTED_PARAMETERS = 57_160


def test_parameter_count_matches_hand_calculation():
    got = count_parameters(SmallCNN())
    assert got == EXPECTED_PARAMETERS, f"ECHEC: obtenu {got} parametres, attendu {EXPECTED_PARAMETERS}"


def test_output_shape():
    out = SmallCNN()(torch.zeros(5, 3, 28, 28))
    expected = (5, NUM_CLASSES)
    assert tuple(out.shape) == expected, f"ECHEC: obtenu {tuple(out.shape)}, attendu {expected}"


def test_model_is_accepted_by_opacus():
    # BatchNorm would show up here; DP-SGD needs per-sample independence.
    errors = ModuleValidator.validate(SmallCNN(), strict=False)
    assert errors == [], f"ECHEC: obtenu {errors}, attendu aucune erreur Opacus"
