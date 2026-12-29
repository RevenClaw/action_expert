"""Scripted pick-and-place that uses the true cube and bin positions. Proves the scene is solvable without a model."""
import numpy as np

OPEN, CLOSE = -1.0, 1.0
HOVER = 0.14  # m above the cube
CARRY_Z = 1.12  # m, world height while carrying (table top is at 0.90)
RELEASE_ABOVE_BIN = 0.055  # m, hand height above the bin centre when letting go


class ScriptedPickPlace:
    def __init__(self, release_height=RELEASE_ABOVE_BIN):
        self.release_height = release_height
        self.phase, self.count, self.grasp_xy = 0, 0, None

    def act(self, obs):
        hand, cube, bin_ = obs["state"][:3], obs["cube_pos"], obs["bin_pos"]
        if self.phase <= 1:
            self.grasp_xy = cube[:2].copy()
        name, target, grip, hold = [
            ("above cube", [*self.grasp_xy, cube[2] + HOVER], OPEN, 0),
            ("down", [*self.grasp_xy, cube[2]], OPEN, 0),
            ("grasp", [*self.grasp_xy, hand[2]], CLOSE, 12),
            ("lift", [*self.grasp_xy, CARRY_Z], CLOSE, 0),
            ("above bin", [*bin_[:2], CARRY_Z], CLOSE, 0),
            ("lower", [*bin_[:2], bin_[2] + self.release_height], CLOSE, 0),
            ("release", [*bin_[:2], hand[2]], OPEN, 12),
            ("retreat", [*bin_[:2], CARRY_Z], OPEN, 0),
        ][self.phase]
        error = np.asarray(target) - hand
        self.count += 1
        done = self.count >= hold if hold else np.linalg.norm(error) < 0.008
        if done and self.phase < 7:
            self.phase, self.count = self.phase + 1, 0
        self.name = name
        return np.concatenate([np.clip(error * 10.0, -0.7, 0.7), np.zeros(3), [grip]])
