"""Regression tests of the motor simulator against tests/reference."""
import json
import os
import warnings

import numpy as np
import pytest

from regressionCases import cases, expectedFailures, repoRoot, runCase

referenceDir = os.path.join(repoRoot, "tests", "reference")

# Define tolerances
scalarRelTol = 1e-4
curveTol = 1e-3
nGrid = 200


def loadReference(caseName: str) -> dict:
    """Load the stored reference outputs of one case."""
    with open(os.path.join(referenceDir, caseName + ".json")) as file:
        return json.load(file)


@pytest.fixture(scope="module", params=sorted(cases))
def caseResult(request: pytest.FixtureRequest) -> tuple:
    """Return case name, reference outputs and new outputs, run once per case."""
    caseName = request.param
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        newResult = runCase(cases[caseName])
    return caseName, loadReference(caseName), newResult


def testScalars(caseResult: tuple) -> None:
    """Check scalar outputs against the reference with a relative tolerance."""
    caseName, reference, newResult = caseResult
    errors = []
    for key, refValue in reference["scalars"].items():
        newValue = newResult["scalars"][key]
        if not np.isclose(newValue, refValue, rtol=scalarRelTol, atol=0.0):
            relError = abs(newValue - refValue) / abs(refValue)
            errors.append(f"{key}: ref={refValue:.6g} new={newValue:.6g} rel={relError:.2e}")
    assert not errors, caseName + ": scalars changed\n  " + "\n  ".join(errors)


def testCurves(caseResult: tuple) -> None:
    """Check time histories on a common time grid, normalised by the reference maximum."""
    caseName, reference, newResult = caseResult

    # Build common grid because the adaptive solver may change its time steps
    tRef = np.array(reference["curves"]["t"])
    tNew = np.array(newResult["curves"]["t"])
    tGrid = np.linspace(0.0, min(tRef[-1], tNew[-1]), nGrid)

    # Compare each curve
    errors = []
    for key in reference["curves"]:
        if key == "t":
            continue
        refCurve = np.interp(tGrid, tRef, reference["curves"][key])
        newCurve = np.interp(tGrid, tNew, newResult["curves"][key])
        normError = np.max(np.abs(newCurve - refCurve)) / np.max(np.abs(refCurve))
        if normError > curveTol:
            errors.append(f"{key}: normalised max error {normError:.2e}")
    assert not errors, caseName + ": curves changed\n  " + "\n  ".join(errors)


@pytest.mark.parametrize("caseName", sorted(expectedFailures))
def testKnownFailuresStillFail(caseName: str) -> None:
    """Check that known failing cases still raise; if one passes, move it to cases."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(Exception):
            runCase(expectedFailures[caseName])
