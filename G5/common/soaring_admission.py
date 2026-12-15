
from __future__ import annotations

from dataclasses import dataclass

SOARING_GLIDE_FIXED = 1
SOARING_PHASE_GLIDING = 1
SOARING_EXIT_NONE = 0


@dataclass(frozen=True)
class GlideAdmission:
    ok: bool
    detail: str


def glide_admission_from_status(
    *,
    fmu_soaring_phase: int | None,
    soaring_mode_effective: int | None,
    soaring_exit_cause: int | None,
    status_age_s: float | None,
    max_age_s: float = 1.5,
) -> GlideAdmission:
    if status_age_s is None:
        return GlideAdmission(False, "no_autosoaring_status")
    if status_age_s > max_age_s:
        return GlideAdmission(False, f"status_stale age_s={status_age_s:.2f}")
    if fmu_soaring_phase is None or soaring_mode_effective is None or soaring_exit_cause is None:
        return GlideAdmission(False, "status_incomplete")
    if int(soaring_exit_cause) != SOARING_EXIT_NONE:
        return GlideAdmission(False, f"exit_latched cause={int(soaring_exit_cause)}")
    if int(soaring_mode_effective) != SOARING_GLIDE_FIXED:
        return GlideAdmission(
            False,
            f"effective_mode={int(soaring_mode_effective)} want={SOARING_GLIDE_FIXED}",
        )
    if int(fmu_soaring_phase) != SOARING_PHASE_GLIDING:
        return GlideAdmission(
            False,
            f"phase={int(fmu_soaring_phase)} want={SOARING_PHASE_GLIDING}",
        )
    return GlideAdmission(
        True,
        f"phase={SOARING_PHASE_GLIDING} effective={SOARING_GLIDE_FIXED} exit=0",
    )
