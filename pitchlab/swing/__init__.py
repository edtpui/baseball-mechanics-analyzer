"""Baseball swing mechanics video analyzer: pose estimation, event detection, kinematics, and comparison
against the Driveline OpenBiomechanics hitting dataset."""

# Swing results from an older version are flagged for a re-run. Separate from the app's, so that a change here does not
# flag every pitching result too. 0.3.0: the bat is tracked. 0.3.1: bat speed is read 6 in from the end
# of the barrel, not 6.5.
__version__ = "0.3.1"
