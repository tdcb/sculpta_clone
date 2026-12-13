//! User-defined printer profiles from JSON, so any printer can be checked without a code change.
//!
//! A profile file names a built-in `base` (default: a generic 0.4 mm FDM template) and overrides only
//! what differs; unknown keys are rejected, so a typo never silently falls back to a default:
//!
//! ```json
//! { "id": "my_printer", "name": "My Printer", "base": "bambu_a1",
//!   "build_volume_mm": [300, 300, 300], "enclosed": true, "max_bridge_mm": 25 }
//! ```
//!
//! [`resolve_printer`] accepts a built-in id, a path to such a `.json` file, or an id whose
//! `<id>.json` sits in the directory named by `SCULTA_PRINT_PROFILES` (built-in ids win).

use crate::profiles::{get_printer, ExclusionZone, Kinematics, PrinterProfile, PurgeModel, Tech};
use serde_json::{Map, Value};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

/// Environment variable naming a directory of `<id>.json` printer profiles.
pub const PROFILES_DIR_ENV: &str = "SCULTA_PRINT_PROFILES";

/// Generic open-frame 0.4 mm FDM template used when a profile has no `base`.
pub const GENERIC_FDM: PrinterProfile = PrinterProfile {
    id: "generic_fdm",
    name: "Generic FDM printer",
    manufacturer: "Generic",
    tech: Tech::Fdm,
    kinematics: Kinematics::Bedslinger,
    build_volume_mm: [220.0, 220.0, 250.0],
    physical_bed_mm: [220.0, 220.0],
    usable_origin_offset_mm: [0.0, 0.0],
    exclusion_zones: &[],
    nozzle_diameters_mm: &[0.4],
    default_nozzle_mm: 0.4,
    xy_resolution_mm: [0.05, 0.05],
    layer_height_range_mm: [0.08, 0.28],
    default_layer_height_mm: 0.20,
    enclosed: false,
    heated_chamber_c: None,
    max_nozzle_temp_c: Some(260),
    max_bed_temp_c: Some(100),
    hardened_nozzle: false,
    multi_material_slots: 1,
    toolheads: 1,
    purge: PurgeModel { supported: false, purge_volume_mm3_per_swap: 0.0, purge_mass_g_per_swap: 0.0, swap_time_s: 0.0 },
    default_overhang_deg: 45.0,
    min_wall_mm: 0.84,
    min_clearance_mm: 0.20,
    max_bridge_mm: 15.0,
    notes: "Generic template for user printer profiles.",
};

fn leak_str(s: &str) -> &'static str {
    Box::leak(s.to_owned().into_boxed_str())
}

fn num(v: &Value, key: &str) -> Result<f64, String> {
    v.as_f64().filter(|x| x.is_finite()).ok_or_else(|| format!("'{key}' must be a finite number"))
}

fn arr<const N: usize>(v: &Value, key: &str) -> Result<[f64; N], String> {
    let a = v.as_array().filter(|a| a.len() == N).ok_or_else(|| format!("'{key}' must be an array of {N} numbers"))?;
    let mut out = [0.0; N];
    for (o, x) in out.iter_mut().zip(a) {
        *o = num(x, key)?;
    }
    Ok(out)
}

fn opt_u16(v: &Value, key: &str) -> Result<Option<u16>, String> {
    if v.is_null() {
        return Ok(None);
    }
    v.as_u64().and_then(|x| u16::try_from(x).ok()).map(Some).ok_or_else(|| format!("'{key}' must be a whole number or null"))
}

fn u16v(v: &Value, key: &str) -> Result<u16, String> {
    v.as_u64().and_then(|x| u16::try_from(x).ok()).ok_or_else(|| format!("'{key}' must be a whole number"))
}

fn boolv(v: &Value, key: &str) -> Result<bool, String> {
    v.as_bool().ok_or_else(|| format!("'{key}' must be true or false"))
}

fn strv<'a>(v: &'a Value, key: &str) -> Result<&'a str, String> {
    v.as_str().filter(|s| !s.trim().is_empty()).ok_or_else(|| format!("'{key}' must be a non-empty string"))
}

fn enum_from<T: serde::de::DeserializeOwned>(v: &Value, key: &str) -> Result<T, String> {
    serde_json::from_value(v.clone()).map_err(|_| format!("'{key}' has an unknown value {v}"))
}

/// Build a profile from a parsed JSON object (see the module docs for the format).
pub fn profile_from_json(obj: &Map<String, Value>) -> Result<PrinterProfile, String> {
    let mut p = match obj.get("base") {
        None => GENERIC_FDM,
        Some(b) => {
            let id = strv(b, "base")?;
            *get_printer(id).ok_or_else(|| format!("'base': unknown built-in printer '{id}'"))?
        }
    };
    for (key, v) in obj {
        let k = key.as_str();
        match k {
            "base" | "comment" | "source" | "sources" => {}
            "id" => p.id = leak_str(strv(v, k)?),
            "name" => p.name = leak_str(strv(v, k)?),
            "manufacturer" => p.manufacturer = leak_str(strv(v, k)?),
            "notes" => p.notes = leak_str(v.as_str().ok_or("'notes' must be a string")?),
            "tech" => p.tech = enum_from(v, k)?,
            "kinematics" => p.kinematics = enum_from(v, k)?,
            "build_volume_mm" => p.build_volume_mm = arr::<3>(v, k)?,
            "physical_bed_mm" => p.physical_bed_mm = arr::<2>(v, k)?,
            "usable_origin_offset_mm" => p.usable_origin_offset_mm = arr::<2>(v, k)?,
            "xy_resolution_mm" => p.xy_resolution_mm = arr::<2>(v, k)?,
            "layer_height_range_mm" => p.layer_height_range_mm = arr::<2>(v, k)?,
            "nozzle_diameters_mm" => {
                let a = v.as_array().ok_or("'nozzle_diameters_mm' must be an array of numbers")?;
                let n: Result<Vec<f64>, String> = a.iter().map(|x| num(x, k)).collect();
                p.nozzle_diameters_mm = Box::leak(n?.into_boxed_slice());
            }
            "default_nozzle_mm" => p.default_nozzle_mm = num(v, k)?,
            "default_layer_height_mm" => p.default_layer_height_mm = num(v, k)?,
            "enclosed" => p.enclosed = boolv(v, k)?,
            "heated_chamber_c" => p.heated_chamber_c = opt_u16(v, k)?,
            "max_nozzle_temp_c" => p.max_nozzle_temp_c = opt_u16(v, k)?,
            "max_bed_temp_c" => p.max_bed_temp_c = opt_u16(v, k)?,
            "hardened_nozzle" => p.hardened_nozzle = boolv(v, k)?,
            "multi_material_slots" => p.multi_material_slots = u16v(v, k)?,
            "toolheads" => p.toolheads = u16v(v, k)?,
            "default_overhang_deg" => p.default_overhang_deg = num(v, k)?,
            "min_wall_mm" => p.min_wall_mm = num(v, k)?,
            "min_clearance_mm" => p.min_clearance_mm = num(v, k)?,
            "max_bridge_mm" => p.max_bridge_mm = num(v, k)?,
            "purge" => {
                let o = v.as_object().ok_or("'purge' must be an object")?;
                for (pk, pv) in o {
                    match pk.as_str() {
                        "supported" => p.purge.supported = boolv(pv, "purge.supported")?,
                        "purge_volume_mm3_per_swap" => p.purge.purge_volume_mm3_per_swap = num(pv, pk)?,
                        "purge_mass_g_per_swap" => p.purge.purge_mass_g_per_swap = num(pv, pk)?,
                        "swap_time_s" => p.purge.swap_time_s = num(pv, pk)?,
                        other => return Err(format!("unknown key 'purge.{other}'")),
                    }
                }
            }
            "exclusion_zones" => {
                let a = v.as_array().ok_or("'exclusion_zones' must be an array")?;
                let mut zones = Vec::with_capacity(a.len());
                for z in a {
                    let o = z.as_object().ok_or("each exclusion zone must be an object")?;
                    let g = |key: &str| o.get(key).ok_or_else(|| format!("exclusion zone is missing '{key}'"));
                    for key in o.keys() {
                        if !["name", "x_min_mm", "y_min_mm", "x_max_mm", "y_max_mm", "z_min_mm", "z_max_mm", "reason"].contains(&key.as_str()) {
                            return Err(format!("unknown exclusion zone key '{key}'"));
                        }
                    }
                    zones.push(ExclusionZone {
                        name: leak_str(strv(g("name")?, "name")?),
                        x_min_mm: num(g("x_min_mm")?, "x_min_mm")?,
                        y_min_mm: num(g("y_min_mm")?, "y_min_mm")?,
                        x_max_mm: num(g("x_max_mm")?, "x_max_mm")?,
                        y_max_mm: num(g("y_max_mm")?, "y_max_mm")?,
                        z_min_mm: o.get("z_min_mm").map(|x| num(x, "z_min_mm")).transpose()?.unwrap_or(0.0),
                        z_max_mm: o.get("z_max_mm").filter(|x| !x.is_null()).map(|x| num(x, "z_max_mm")).transpose()?,
                        reason: leak_str(o.get("reason").and_then(Value::as_str).unwrap_or("user-defined")),
                    });
                }
                p.exclusion_zones = Box::leak(zones.into_boxed_slice());
            }
            other => return Err(format!("unknown key '{other}' (check the spelling; see `sculta-print profiles --json` for field names)")),
        }
    }
    if !obj.contains_key("id") {
        return Err("missing 'id'".into());
    }
    if obj.get("base").is_none() && !obj.contains_key("build_volume_mm") {
        return Err("a profile without 'base' must set 'build_volume_mm'".into());
    }
    if !obj.contains_key("physical_bed_mm") && obj.contains_key("build_volume_mm") {
        p.physical_bed_mm = [p.build_volume_mm[0], p.build_volume_mm[1]];
    }
    validate(&p)?;
    Ok(p)
}

fn validate(p: &PrinterProfile) -> Result<(), String> {
    let pos = |x: f64, what: &str| if x > 0.0 && x.is_finite() { Ok(()) } else { Err(format!("'{what}' must be > 0")) };
    for (i, v) in p.build_volume_mm.iter().enumerate() {
        pos(*v, &format!("build_volume_mm[{i}]"))?;
    }
    pos(p.physical_bed_mm[0], "physical_bed_mm")?;
    pos(p.physical_bed_mm[1], "physical_bed_mm")?;
    pos(p.default_layer_height_mm, "default_layer_height_mm")?;
    let [lo, hi] = p.layer_height_range_mm;
    if !(lo > 0.0 && lo <= hi && (lo..=hi).contains(&p.default_layer_height_mm)) {
        return Err("layer_height_range_mm must be [min, max] with min <= default_layer_height_mm <= max".into());
    }
    if p.tech == Tech::Fdm {
        pos(p.default_nozzle_mm, "default_nozzle_mm")?;
        if !p.nozzle_diameters_mm.iter().any(|n| (n - p.default_nozzle_mm).abs() < 1e-9) {
            return Err("default_nozzle_mm must be one of nozzle_diameters_mm".into());
        }
    }
    if !(0.0..=90.0).contains(&p.default_overhang_deg) {
        return Err("default_overhang_deg must be within 0..=90".into());
    }
    for (v, what) in [(p.min_wall_mm, "min_wall_mm"), (p.min_clearance_mm, "min_clearance_mm"), (p.max_bridge_mm, "max_bridge_mm")] {
        if !(v >= 0.0 && v.is_finite()) {
            return Err(format!("'{what}' must be >= 0"));
        }
    }
    if p.toolheads == 0 {
        return Err("'toolheads' must be >= 1".into());
    }
    if p.multi_material_slots == 0 {
        return Err("'multi_material_slots' must be >= 1".into());
    }
    if get_printer(p.id).is_some() {
        return Err(format!("'id' {} is a built-in printer; give the custom profile its own id", p.id));
    }
    Ok(())
}

fn cache() -> &'static Mutex<HashMap<PathBuf, &'static PrinterProfile>> {
    static C: OnceLock<Mutex<HashMap<PathBuf, &'static PrinterProfile>>> = OnceLock::new();
    C.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Load (once per path; the profile lives for the rest of the process) a printer profile JSON file.
pub fn load_printer_file(path: &Path) -> Result<&'static PrinterProfile, String> {
    let key = path.canonicalize().map_err(|e| format!("printer profile {}: {e}", path.display()))?;
    if let Some(p) = cache().lock().map_err(|_| "profile cache poisoned")?.get(&key) {
        return Ok(p);
    }
    let text = std::fs::read_to_string(&key).map_err(|e| format!("printer profile {}: {e}", path.display()))?;
    let v: Value = serde_json::from_str(&text).map_err(|e| format!("printer profile {}: invalid JSON: {e}", path.display()))?;
    let obj = v.as_object().ok_or_else(|| format!("printer profile {}: expected a JSON object", path.display()))?;
    let p = profile_from_json(obj).map_err(|e| format!("printer profile {}: {e}", path.display()))?;
    let leaked: &'static PrinterProfile = Box::leak(Box::new(p));
    cache().lock().map_err(|_| "profile cache poisoned")?.insert(key, leaked);
    Ok(leaked)
}

/// Profiles in the `SCULTA_PRINT_PROFILES` directory (sorted by file name; invalid files are errors).
pub fn list_custom_printers() -> Result<Vec<&'static PrinterProfile>, String> {
    let Some(dir) = std::env::var_os(PROFILES_DIR_ENV) else { return Ok(Vec::new()) };
    let mut files: Vec<PathBuf> = std::fs::read_dir(&dir)
        .map_err(|e| format!("{PROFILES_DIR_ENV}={}: {e}", Path::new(&dir).display()))?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x == "json"))
        .collect();
    files.sort();
    files.iter().map(|f| load_printer_file(f)).collect()
}

/// `Ok(None)` = not found anywhere; `Err` = found but invalid (the message says why).
pub fn resolve_printer(id_or_path: &str) -> Result<Option<&'static PrinterProfile>, String> {
    if let Some(p) = get_printer(id_or_path) {
        return Ok(Some(p));
    }
    let path = Path::new(id_or_path);
    if id_or_path.ends_with(".json") || path.is_file() {
        return load_printer_file(path).map(Some);
    }
    if let Some(dir) = std::env::var_os(PROFILES_DIR_ENV) {
        let f = Path::new(&dir).join(format!("{id_or_path}.json"));
        if f.is_file() {
            let p = load_printer_file(&f)?;
            if p.id != id_or_path {
                return Err(format!("printer profile {}: its 'id' is '{}', expected '{id_or_path}'", f.display(), p.id));
            }
            return Ok(Some(p));
        }
    }
    Ok(None)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(s: &str) -> Result<PrinterProfile, String> {
        let v: Value = serde_json::from_str(s).map_err(|e| e.to_string())?;
        profile_from_json(v.as_object().ok_or("not an object")?)
    }

    #[test]
    fn base_and_overrides() {
        let p = parse(r#"{"id":"big_a1","name":"Big A1","base":"bambu_a1","build_volume_mm":[330,320,325],"max_bridge_mm":25}"#).unwrap();
        let a1 = get_printer("bambu_a1").unwrap();
        assert_eq!(p.build_volume_mm, [330.0, 320.0, 325.0]);
        assert_eq!(p.physical_bed_mm, [330.0, 320.0]); // follows the new volume unless given
        assert_eq!(p.max_bridge_mm, 25.0);
        assert_eq!(p.kinematics, a1.kinematics);
        assert_eq!(p.multi_material_slots, a1.multi_material_slots);
        let g = parse(r#"{"id":"my_ender","name":"Ender","build_volume_mm":[220,220,250],"kinematics":"bedslinger"}"#).unwrap();
        assert_eq!(g.tech, Tech::Fdm);
        assert_eq!(g.default_nozzle_mm, 0.4);
    }

    #[test]
    fn mistakes_are_rejected() {
        assert!(parse(r#"{"id":"x","build_volum_mm":[1,1,1]}"#).unwrap_err().contains("unknown key 'build_volum_mm'"));
        assert!(parse(r#"{"id":"x"}"#).unwrap_err().contains("build_volume_mm"));
        assert!(parse(r#"{"name":"x","build_volume_mm":[1,1,1]}"#).unwrap_err().contains("missing 'id'"));
        assert!(parse(r#"{"id":"x","base":"nope"}"#).unwrap_err().contains("unknown built-in"));
        assert!(parse(r#"{"id":"x","build_volume_mm":[0,1,1]}"#).unwrap_err().contains("> 0"));
        assert!(parse(r#"{"id":"x","build_volume_mm":[1,1,1],"kinematics":"delta"}"#).unwrap_err().contains("unknown value"));
        assert!(parse(r#"{"id":"x","build_volume_mm":[1,1,1],"default_nozzle_mm":0.6}"#).unwrap_err().contains("nozzle_diameters_mm"));
        assert!(parse(r#"{"id":"bambu_a1","base":"bambu_a1"}"#).unwrap_err().contains("built-in"));
    }
}
