"""Post-hoc error analysis on validation and test listings. No model fitting occurs here."""

import numpy as np
import pandas as pd


def structural_cells(frame):
    """Define peers using listing details available before the nightly price is known."""
    capacity = pd.cut(
        frame["accommodates"], bins=[-np.inf, 2, 4, 6, np.inf], labels=["1–2", "3–4", "5–6", "7+"]
    )
    return pd.DataFrame({
        "neighbourhood": frame["neighbourhood_cleansed"].astype("string").fillna("Unknown"),
        "room_type": frame["room_type"].astype("string").fillna("Unknown"),
        "capacity_band": capacity.astype("string").fillna("Unknown"),
    }).reset_index(drop=True)


def peer_reference(train, threshold):
    """Calculate comparable counts and price distributions in the initial training partition."""
    cells = structural_cells(train)
    keys = list(cells)
    cells["price"] = train["target"].to_numpy()
    cells["high"] = cells["price"] > threshold
    groups = cells.groupby(keys, sort=False)
    reference = groups.agg(n_train=("price", "size"), n_high_train=("high", "sum"), peer_median=("price", "median"))
    reference["peer_iqr"] = groups["price"].quantile(.75) - groups["price"].quantile(.25)
    return reference


def capacity_errors(validation, predictions):
    """Score fixed validation predictions by the guest capacity advertised before pricing."""
    actual = validation["target"].to_numpy()
    error = np.abs(np.asarray(predictions) - actual)
    rows = pd.DataFrame({
        "capacity_band": structural_cells(validation)["capacity_band"],
        "host_id": validation["host_id"].to_numpy(),
        "absolute_error": error,
        "absolute_percentage_error": 100 * error / actual,
    })
    result = rows.groupby("capacity_band", as_index=False).agg(
        n=("absolute_error", "size"),
        hosts=("host_id", "nunique"),
        mae=("absolute_error", "mean"),
        median_ae=("absolute_error", "median"),
        median_absolute_percentage_error=("absolute_percentage_error", "median"),
    )
    result.insert(0, "split", "validation")
    return result


def diagnose(train, val, test, val_selected, val_baseline, test_selected, test_baseline):
    """Return group residuals, structural characteristics and training support for fixed predictions.

    Each median in the support analysis takes one vote per held-out listing. Local median prices
    and local IQRs use cells with at least ten initial-training listings. Relative errors divide
    by the observed nightly price, which is strictly positive in the modelling sample.
    """
    threshold = float(train["target"].quantile(.95))
    reference = peer_reference(train, threshold)
    gaps, traits, support = [], [], []
    for split, frame, predictions, baseline in (
        ("validation", val, val_selected, val_baseline),
        ("test", test, test_selected, test_baseline),
    ):
        actual = frame["target"].to_numpy()
        predictions = np.asarray(predictions)
        residual = predictions - actual
        abs_error = np.abs(residual)
        baseline_error = np.abs(np.asarray(baseline) - actual)
        cells = structural_cells(frame)
        peers = cells.join(reference, on=list(cells), validate="many_to_one")
        peers[["n_train", "n_high_train"]] = peers[["n_train", "n_high_train"]].fillna(0)
        for band, mask in (("at_or_below_p95", actual <= threshold), ("above_p95", actual > threshold)):
            group = frame.loc[mask]
            peer_group = peers.loc[mask]
            supported = peer_group["n_train"] >= 10
            supported_peers = peer_group.loc[supported]
            labels = {"split": split, "band": band, "n": len(group)}
            gaps.append({
                **labels,
                "hosts": int(group["host_id"].nunique()),
                "threshold": threshold,
                "actual_median": float(np.median(actual[mask])),
                "predicted_median": float(np.median(predictions[mask])),
                "mean_signed_error": float(residual[mask].mean()),
                "median_signed_error": float(np.median(residual[mask])),
                "underprediction_share": float((residual[mask] < 0).mean()),
                "median_absolute_percentage_error": float(100 * np.median(abs_error[mask] / actual[mask])),
                "mae": float(abs_error[mask].mean()),
                "absolute_error_share": float(abs_error[mask].sum() / abs_error.sum()),
                "baseline_mae": float(baseline_error[mask].mean()),
            })
            traits.append({
                **labels,
                "median_accommodates": group["accommodates"].median(),
                "median_bedrooms": group["bedrooms"].median(),
                "median_bathrooms": group["bathrooms"].median(),
                "median_amenity_count": group["amenity_count"].median(),
                "entire_home_share": (group["room_type"] == "Entire home/apt").mean(),
                "beachfront_tag_share": group["tag_beachfront"].mean(),
            })
            support.append({
                **labels,
                "supported_n": int(supported.sum()),
                "median_training_comparables": peer_group["n_train"].median(),
                "median_training_premium_comparables": peer_group["n_high_train"].median(),
                "share_no_premium_comparables": (peer_group["n_high_train"] == 0).mean(),
                "share_fewer_than_ten_comparables": (~supported).mean(),
                "median_premium_share_supported_cells": (
                    supported_peers["n_high_train"] / supported_peers["n_train"]
                ).median(),
                "median_of_peer_cell_medians": supported_peers["peer_median"].median(),
                "median_of_peer_cell_iqrs": supported_peers["peer_iqr"].median(),
                "median_observed_to_peer_median_ratio": np.median(
                    actual[mask][supported.to_numpy()] / supported_peers["peer_median"].to_numpy()
                ) if supported.any() else np.nan,
            })
    return {
        "capacity_errors": capacity_errors(val, val_selected),
        "tail_gap": pd.DataFrame(gaps),
        "tail_traits": pd.DataFrame(traits),
        "tail_support": pd.DataFrame(support),
    }
