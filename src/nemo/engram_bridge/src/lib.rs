use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::{fs, panic::catch_unwind, path::Path, ptr, slice, str};
use tokenizers::{Tokenizer, utils::parallelism};

const TOKENIZER: &str = "c90dfa01249db1be4245780a052ede752e1361c612ac6d08e2bdada7d599476b";
const LOOKUP: &str = "35095583da733b0d4eafed81bcaf1da75813958f8d6a08462ac71bfac368a391";

// Do not make production startup depend on AF_ALG availability inside the
// service container. Hash exactly the image subsequently uploaded by Graft.
#[unsafe(no_mangle)]
unsafe extern "C" fn nemo_engram_adapter(data: *const u8, len: usize) -> bool {
    const ADAPTER: &str = "a4b95bbabaaa4d95b4cba3642d9ec34ac1f1c7d3381f53ec331beeb3f335601c";
    // SAFETY: read_v3 supplies the complete live vector for this call.
    let image = unsafe { slice::from_raw_parts(data, len) };
    format!("{:x}", Sha256::digest(image)) == ADAPTER
}

#[unsafe(no_mangle)]
unsafe extern "C" fn nemo_loop_adapter(data: *const u8, len: usize) -> bool {
    const BRIDGE: &str = "68bb3af115f267b5b52b15a65757abd4de91806c0d54a1351b192a0be265ef12";
    const PREDICTOR: &str = "044092a3f0513cc3273f90f59dbb3bfe0941dac749d4783842dad8a0df8c1db8";
    // SAFETY: Hyperloop supplies its complete immutable image for this call.
    let image = unsafe { slice::from_raw_parts(data, len) };
    let Some((bridge, predictor)) = image.split_at_checked(9_492_944) else {
        return false;
    };
    format!("{:x}", Sha256::digest(bridge)) == BRIDGE
        && format!("{:x}", Sha256::digest(predictor)) == PREDICTOR
}

fn pinned(path: &Path, digest: &str) -> Option<Vec<u8>> {
    let bytes = fs::read(path).ok()?;
    (format!("{:x}", Sha256::digest(&bytes)) == digest).then_some(bytes)
}

#[derive(Deserialize)]
struct Lookup {
    token_map: Vec<i32>,
    pad_id: i32,
    primes: [u32; 24],
    multipliers: [i64; 4],
}

impl Lookup {
    fn rows(&self, ids: &[u32]) -> [u32; 24] {
        let mut rows = [u32::MAX; 24];
        if ids.is_empty() {
            return rows;
        }
        // Missing or unmapped ID pads this slot and *all* older slots.
        let mut recent = ids
            .iter()
            .rev()
            .map_while(|&id| {
                self.token_map
                    .get(id as usize)
                    .copied()
                    .filter(|&t| t != -1)
            })
            .fuse();
        let mut rolling = 0i64;
        let mut offset = 0;
        let mut heads = rows.iter_mut().zip(self.primes);
        for (i, mult) in self.multipliers.iter().enumerate() {
            let token = recent.next().unwrap_or(self.pad_id);
            rolling ^= mult.wrapping_mul(i64::from(token));
            if i != 0 {
                for (row, prime) in heads.by_ref().take(8) {
                    *row = offset + rolling.rem_euclid(i64::from(prime)) as u32;
                    offset += prime;
                }
            }
        }
        rows
    }
}

// A boundary proof for the SHA-pinned tokenizer, not general BPE. No
// normalizer or added token consumes an ASCII space; none of the split
// expressions can span a graphic ASCII byte and a following space. The
// separator belongs to the right piece (e.g. " word"). Each such piece
// yields at least one ID, and the lookup sees only the final four IDs.
fn lookup_tail(text: &str) -> &str {
    text.as_bytes()
        .windows(2)
        .enumerate()
        .rev()
        .filter(|(_, w)| w[0].is_ascii_graphic() && w[1] == b' ')
        .nth(3)
        .map_or(text, |(i, _)| &text[i + 1..])
}

struct Donor {
    tokenizer: Tokenizer,
    lookup: Lookup,
}

impl Donor {
    fn load(root: &Path) -> Option<Self> {
        let dir = root.join("donor");
        let lookup = serde_json::from_slice(&pinned(&dir.join("L1-lookup.json"), LOOKUP)?).ok()?;
        parallelism::set_parallelism(false);
        let mut tokenizer =
            Tokenizer::from_bytes(pinned(&dir.join("tokenizer.json"), TOKENIZER)?).ok()?;
        // The pinned JSON has neither truncation nor padding. Disable BPE result caching.
        let mut model = tokenizer.get_model().clone();
        model.resize_cache(0);
        tokenizer.with_model(model);
        Some(Self { tokenizer, lookup })
    }
}

// Keep layout synchronized with engram_bridge.hpp.
#[repr(C)]
#[derive(Clone, Copy)]
struct Suffix {
    win: [u8; 256],
    pend: [u8; 4],
    len: u16,
    pending: u16,
}
const _: () = assert!(size_of::<Suffix>() == 264);

impl Suffix {
    fn append(&mut self, codepoint: &[u8]) {
        let len = usize::from(self.len);
        let mut trim = (len + codepoint.len()).saturating_sub(self.win.len());
        while trim < len && self.win[trim] & 0xc0 == 0x80 {
            trim += 1;
        }
        if trim != 0 {
            self.win.copy_within(trim..len, 0);
        }
        let end = len - trim + codepoint.len();
        self.win[len - trim..end].copy_from_slice(codepoint);
        self.win[end..len.max(end)].fill(0);
        self.len = end as u16;
    }

    fn advance(&mut self, bytes: &[u8]) -> Option<&str> {
        if self.pending > 3 || usize::from(self.len) > self.win.len() {
            return None;
        }
        for &byte in bytes {
            self.pend[usize::from(self.pending)] = byte;
            self.pending += 1;
            while self.pending != 0 {
                // The oracle waits for nominal width even for invalid prefixes.
                // On rejection it consumes only the lead, not a maximal subpart.
                let width = match self.pend[0] {
                    0xc0..=0xdf => 2,
                    0xe0..=0xef => 3,
                    0xf0..=0xf7 => 4,
                    _ => 1,
                };
                if usize::from(self.pending) < width {
                    break;
                }
                let buf = self.pend;
                let consumed = if str::from_utf8(&buf[..width]).is_ok() {
                    self.append(&buf[..width]);
                    width
                } else {
                    self.append("\u{fffd}".as_bytes());
                    1
                };
                self.pend.copy_within(consumed.., 0);
                self.pending -= consumed as u16;
                self.pend[usize::from(self.pending)..].fill(0);
            }
        }
        str::from_utf8(&self.win[..usize::from(self.len)]).ok()
    }
}

#[unsafe(no_mangle)]
unsafe extern "C" fn nemo_engram_open(root: *const u8, len: usize) -> *mut Donor {
    catch_unwind(|| {
        // SAFETY: Bridge supplies a live std::string for this call.
        let bytes = unsafe { slice::from_raw_parts(root, len) };
        Donor::load(Path::new(str::from_utf8(bytes).ok()?))
    })
    .ok()
    .flatten()
    .map_or(ptr::null_mut(), |d| Box::into_raw(Box::new(d)))
}

#[unsafe(no_mangle)]
unsafe extern "C" fn nemo_engram_close(donor: *mut Donor) {
    // SAFETY: the non-copyable Bridge owns exactly one successful open.
    drop(unsafe { Box::from_raw(donor) });
}

#[unsafe(no_mangle)]
unsafe extern "C" fn nemo_engram_step(
    donor: &Donor,
    state: &mut Suffix,
    data: *const u8,
    len: usize,
    rows: *mut [u32; 24],
) -> bool {
    let mut next = *state;
    let result = catch_unwind(move || {
        let bytes = if len == 0 {
            &[]
        } else {
            // SAFETY: nonempty string_view is valid for this call only.
            unsafe { slice::from_raw_parts(data, len) }
        };
        let text = next.advance(bytes)?;
        if !rows.is_null() {
            let encoding = donor.tokenizer.encode_fast(lookup_tail(text), false).ok()?;
            // SAFETY: feed supplies 24 writable u32s disjoint from state and donor.
            unsafe { rows.write(donor.lookup.rows(encoding.get_ids())) };
        }
        Some(next)
    });
    if let Ok(Some(next)) = result {
        *state = next;
        true
    } else {
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blocked_history_and_signed_rollover() {
        let lookup = Lookup {
            token_map: vec![2, -1, 3],
            pad_id: 0,
            primes: [7; 24],
            multipliers: [1 << 62, 1, 1, 1],
        };
        // 2 * 2^62 wraps to i64::MIN; Python (-2**63) % 7 == 6.
        for ids in [&[0][..], &[2, 1, 0], &[2, 99, 0]] {
            assert_eq!(lookup.rows(ids), std::array::from_fn(|i| 7 * i as u32 + 6));
        }
        assert_eq!(lookup.rows(&[2, 1]), std::array::from_fn(|i| 7 * i as u32));
        assert_eq!(lookup.rows(&[]), [u32::MAX; 24]);
    }
}
