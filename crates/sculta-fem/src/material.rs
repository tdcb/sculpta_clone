//! Linear-elastic isotropic material library.
//!
//! Values are typical room-temperature datasheet figures (the same kind of
//! defaults FreeCAD's material cards and SOLIDWORKS' material library ship).
//! They are good enough for a first-pass study; verify them against your
//! supplier's data before relying on a result. Printed polymers are
//! additionally anisotropic and weaker across layers than the bulk values here.

use serde::Serialize;

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct FemMaterial {
    pub id: String,
    pub name: String,
    /// Young's modulus [Pa].
    pub youngs_modulus_pa: f64,
    /// Poisson's ratio [-].
    pub poisson_ratio: f64,
    /// Density [kg/m^3].
    pub density_kg_m3: f64,
    /// Tensile yield strength used for the factor-of-safety plot [Pa].
    pub yield_strength_pa: f64,
}

impl FemMaterial {
    pub fn new(id: &str, name: &str, e_gpa: f64, nu: f64, rho: f64, sy_mpa: f64) -> Self {
        Self {
            id: id.into(),
            name: name.into(),
            youngs_modulus_pa: e_gpa * 1e9,
            poisson_ratio: nu,
            density_kg_m3: rho,
            yield_strength_pa: sy_mpa * 1e6,
        }
    }

    /// Reject physically meaningless constants before they reach the solver.
    pub fn validate(&self) -> Result<(), String> {
        let ok = |v: f64| v.is_finite() && v > 0.0;
        if !ok(self.youngs_modulus_pa) {
            return Err(format!(
                "Young's modulus must be > 0, got {}",
                self.youngs_modulus_pa
            ));
        }
        if !(self.poisson_ratio.is_finite()
            && self.poisson_ratio > -1.0
            && self.poisson_ratio < 0.5)
        {
            return Err(format!(
                "Poisson's ratio must be in (-1, 0.5), got {}",
                self.poisson_ratio
            ));
        }
        if !(self.density_kg_m3.is_finite() && self.density_kg_m3 >= 0.0) {
            return Err(format!("density must be >= 0, got {}", self.density_kg_m3));
        }
        if !ok(self.yield_strength_pa) {
            return Err(format!(
                "yield strength must be > 0, got {}",
                self.yield_strength_pa
            ));
        }
        Ok(())
    }
}

/// Built-in material library: (id, aliases, constructor args).
pub fn list_materials() -> Vec<FemMaterial> {
    vec![
        FemMaterial::new(
            "steel_s235",
            "Structural steel S235",
            210.0,
            0.30,
            7850.0,
            235.0,
        ),
        FemMaterial::new(
            "stainless_304",
            "Stainless steel AISI 304",
            193.0,
            0.29,
            8000.0,
            215.0,
        ),
        FemMaterial::new(
            "aluminum_6061_t6",
            "Aluminium 6061-T6",
            68.9,
            0.33,
            2700.0,
            276.0,
        ),
        FemMaterial::new(
            "titanium_ti6al4v",
            "Titanium Ti-6Al-4V (annealed)",
            113.8,
            0.342,
            4430.0,
            880.0,
        ),
        FemMaterial::new(
            "pla",
            "PLA (bulk, printed parts are weaker)",
            3.5,
            0.36,
            1240.0,
            50.0,
        ),
        FemMaterial::new("abs", "ABS (bulk)", 2.1, 0.35, 1040.0, 40.0),
        FemMaterial::new("petg", "PETG (bulk)", 2.0, 0.38, 1270.0, 50.0),
        FemMaterial::new("nylon_pa12", "Nylon PA12 (SLS)", 1.7, 0.39, 1010.0, 48.0),
    ]
}

/// Look up a material by id or common alias (case-insensitive).
pub fn get_material(id: &str) -> Option<FemMaterial> {
    let key = id.trim().to_ascii_lowercase().replace(['-', ' '], "_");
    let canonical = match key.as_str() {
        "steel" | "s235" | "structural_steel" => "steel_s235",
        "stainless" | "ss304" | "304" => "stainless_304",
        "aluminum" | "aluminium" | "al" | "al6061" | "6061" => "aluminum_6061_t6",
        "titanium" | "ti" | "ti64" => "titanium_ti6al4v",
        "nylon" | "pa12" => "nylon_pa12",
        other => other,
    };
    list_materials().into_iter().find(|m| m.id == canonical)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn library_is_valid_and_aliases_resolve() {
        for m in list_materials() {
            m.validate().unwrap();
        }
        assert_eq!(get_material("Steel").unwrap().id, "steel_s235");
        assert_eq!(get_material("aluminium").unwrap().id, "aluminum_6061_t6");
        assert!(get_material("unobtainium").is_none());
    }
}
