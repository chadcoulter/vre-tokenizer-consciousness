use std::collections::HashMap;

/// English gematria mapping (ground truth)
/// A=1..Z=26 with k=20, l=30, m=40, n=50, o=60, p=70, q=80, r=90, s=100, t=200, u=21, v=22, w=23, x=24, y=25, z=26
pub static GEMATRIA_MAP: phf::Map<char, u32> = phf::phf_map! {
    'a' => 1, 'b' => 2, 'c' => 3, 'd' => 4, 'e' => 5, 'f' => 6, 'g' => 7, 'h' => 8, 'i' => 9, 'j' => 10,
    'k' => 20, 'l' => 30, 'm' => 40, 'n' => 50, 'o' => 60, 'p' => 70, 'q' => 80, 'r' => 90, 's' => 100,
    't' => 200, 'u' => 21, 'v' => 22, 'w' => 23, 'x' => 24, 'y' => 25, 'z' => 26,
    ' ' => 0, '\n' => 0, '\t' => 0,
};

/// Mod-3 semantic axis names (using char keys for phf compatibility)
pub static MOD3_AXIS_NAMES: phf::Map<char, &'static str> = phf::phf_map! {
    '0' => "Stasis",
    '1' => "Flux",
    '2' => "Synthesis",
};

/// Fallback hash map for dynamic access
lazy_static::lazy_static! {
    pub static ref GEMATRIA_HASH: HashMap<char, u32> = {
        let mut m = HashMap::new();
        for (k, v) in GEMATRIA_MAP.entries() {
            m.insert(*k, *v);
        }
        m
    };
}

/// Gematria mapping interface
pub trait GematriaMap {
    fn get(&self, ch: char) -> u32;
    fn contains(&self, ch: char) -> bool;
}

impl GematriaMap for phf::Map<char, u32> {
    fn get(&self, ch: char) -> u32 {
        self.get(&ch.to_ascii_lowercase()).copied().unwrap_or(0)
    }

    fn contains(&self, ch: char) -> bool {
        self.contains_key(&ch.to_ascii_lowercase())
    }
}

impl GematriaMap for HashMap<char, u32> {
    fn get(&self, ch: char) -> u32 {
        self.get(&ch.to_ascii_lowercase()).copied().unwrap_or(0)
    }

    fn contains(&self, ch: char) -> bool {
        self.contains_key(&ch.to_ascii_lowercase())
    }
}