#!/usr/bin/env python3
"""CPU tests of the real capture writer and the diagnostic source boundary."""
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("capture_index", Path(__file__).with_name("index_mtp_hidden_capture.py"))
indexer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(indexer)

WRITER = r'''
#include "strata/core/mtp_hidden_capture.hpp"
#include <cassert>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <vector>
using strata::core::MtpHiddenCapture;
int main(int argc, char** argv) {
    if (argc != 3) return 2;
    const std::string mode(argv[1]), directory(argv[2]);
    std::string err;
    MtpHiddenCapture capture;
    if (mode == "reject_init") {
        if (capture.init(directory, 1, 3, false, 4497408, err)) return 3;
        if (capture.enabled()) return 4;
        std::cout << "REFUSED\n";
        return 0;
    }
    if (!capture.init(directory, 1, 3, false, 4497408, err)) {
        std::cerr << err << '\n'; return 5;
    }
    std::vector<float> hn(MtpHiddenCapture::kValues), h2(MtpHiddenCapture::kValues);
    for (size_t i = 0; i < hn.size(); ++i) {
        hn[i] = static_cast<float>(static_cast<int>(i % 127) - 63) / 128;
        h2[i] = static_cast<float>(static_cast<int>(i % 101) - 50) / 64;
    }
    MtpHiddenCapture::Sample sample{1, 0, 2560, 32768, 32768, -64, 0, 2560, 0, false};
    if (mode == "invalid_sample") {
        auto bad = sample;
        bad.sample_cell = 2553;
        if (capture.write(hn.data(), h2.data(), bad, err) || capture.count() != 0) return 6;
        bad = sample;
        bad.skipped_rows = 1;
        if (capture.write(hn.data(), h2.data(), bad, err) || capture.count() != 0) return 7;
        if (capture.write(nullptr, h2.data(), sample, err) || capture.count() != 0) return 8;
        std::cout << "REFUSED\n";
        return 0;
    }
    if (mode == "collision") {
        std::ofstream existing(std::filesystem::path(directory) / "sample-0000.hn.f32");
        existing << "sentinel";
        existing.close();
        if (capture.write(hn.data(), h2.data(), sample, err) || capture.count() != 0) return 9;
        std::cout << "REFUSED\n";
        return 0;
    }
    const int count = mode == "cap" ? MtpHiddenCapture::kMaxSamples : 2;
    for (int i = 0; i < count; ++i) {
        if (i == 1) sample = {2, 61440, 4095, 65536, 32768, 32704, 65520, 4095, 0, false};
        sample.profile_seq = i + 1;
        if (!capture.write(hn.data(), h2.data(), sample, err)) {
            std::cerr << err << '\n'; return 10;
        }
    }
    if (mode == "cap" && (capture.room() || capture.write(hn.data(), h2.data(), sample, err))) return 11;
    std::cout << capture.count() << '\n';
}
'''


class CaptureFiles(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.build = tempfile.TemporaryDirectory(prefix="mtp-hidden-writer-")
        build = Path(cls.build.name)
        (build / "writer.cpp").write_text(WRITER)
        cls.writer = build / "writer"
        subprocess.run(["g++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror",
                        "-fsanitize=undefined", "-fno-sanitize-recover=undefined", "-I", str(ROOT / "include"),
                        str(build / "writer.cpp"), "-o", str(cls.writer)], check=True, capture_output=True, text=True)

    @classmethod
    def tearDownClass(cls):
        cls.build.cleanup()

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="mtp-hidden-capture-")
        self.base = Path(self.tmp.name)
        self.capture = self.base / "capture"

    def tearDown(self):
        self.tmp.cleanup()

    def run_writer(self, mode, directory=None):
        result = subprocess.run([str(self.writer), mode, str(directory or self.capture)],
                                check=True, capture_output=True, text=True)
        return result.stdout.strip()

    def test_actual_writer_and_complete_private_index(self):
        self.assertEqual(self.run_writer("emit"), "2")
        receipt = indexer.index_capture(self.capture)
        self.assertEqual(receipt["status"], "CAPTURE_INDEXED_NOT_QUALIFIED")
        self.assertEqual(receipt["sample_count"], 2)
        self.assertEqual([s["sample_cell"] for s in receipt["samples"]], [0, 65520])
        self.assertEqual(self.capture.stat().st_mode & 0o777, 0o700)
        for sample in receipt["samples"]:
            for tensor in ("hn", "h2"):
                raw = (self.capture / sample[tensor]["file"]).read_bytes()
                self.assertEqual(len(raw), 262144)
                self.assertEqual(hashlib.sha256(raw).hexdigest(), sample[tensor]["sha256"])
        self.assertNotEqual(receipt["samples"][0]["hn"]["sha256"], receipt["samples"][0]["h2"]["sha256"])

    def test_fresh_directory_and_path_bounds(self):
        self.capture.mkdir()
        sentinel = self.capture / "untouched"
        sentinel.write_text("keep")
        self.assertEqual(self.run_writer("reject_init"), "REFUSED")
        self.assertEqual(sentinel.read_text(), "keep")
        for path in ("relative-capture", str(self.base / ".." / "unsafe"),
                     str(self.base) + "/" + "x" * 1025, str(self.base) + "/bad\nname"):
            with self.subTest(path=str(path)[:60]):
                self.assertEqual(self.run_writer("reject_init", path), "REFUSED")

    def test_invalid_sample_has_no_completion_or_raw_files(self):
        self.assertEqual(self.run_writer("invalid_sample"), "REFUSED")
        self.assertEqual({p.name for p in self.capture.iterdir()}, {"manifest.json"})

    def test_exclusive_tensor_creation_preserves_existing_bytes(self):
        self.assertEqual(self.run_writer("collision"), "REFUSED")
        self.assertEqual((self.capture / "sample-0000.hn.f32").read_text(), "sentinel")
        self.assertFalse((self.capture / "sample-0000.json").exists())
        with self.assertRaises(ValueError):
            indexer.index_capture(self.capture)

    def test_fixed_64_sample_bound(self):
        self.assertEqual(self.run_writer("cap"), "64")
        self.assertEqual(len(list(self.capture.glob("sample-*.json"))), 64)
        self.assertFalse((self.capture / "sample-0064.hn.f32").exists())
        self.assertFalse((self.capture / "sample-0064.json").exists())

    def test_index_rejects_corruption_partial_files_and_symlink(self):
        self.run_writer("emit")
        raw_path = self.capture / "sample-0000.hn.f32"
        original = raw_path.read_bytes()
        raw_path.write_bytes(bytes([original[0] ^ 1]) + original[1:])
        with self.assertRaisesRegex(ValueError, "fingerprint"):
            indexer.index_capture(self.capture)
        raw_path.write_bytes(original[:-4])
        with self.assertRaisesRegex(ValueError, "truncated"):
            indexer.index_capture(self.capture)
        raw_path.write_bytes(original)
        extra = self.capture / "sample-0002.hn.f32"
        extra.write_bytes(b"partial")
        with self.assertRaisesRegex(ValueError, "incomplete"):
            indexer.index_capture(self.capture)
        extra.unlink()
        outside = self.base / "outside.f32"
        raw_path.rename(outside)
        raw_path.symlink_to(outside)
        with self.assertRaisesRegex(ValueError, "regular"):
            indexer.index_capture(self.capture)

    def test_index_rejects_unwritten_poison_even_with_matching_fingerprint(self):
        self.run_writer("emit")
        tensor_path = self.capture / "sample-0000.hn.f32"
        raw = b"\xff" * indexer.BYTES
        tensor_path.write_bytes(raw)
        record_path = self.capture / "sample-0000.json"
        record = json.loads(record_path.read_text())
        record["hn"]["fnv1a64"] = indexer.fnv1a64(raw)
        record_path.write_text(json.dumps(record))
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            indexer.index_capture(self.capture)


class CaptureSourceBoundary(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = (ROOT / "src/core/mtp.cpp").read_text()

    def function(self, name):
        return re.search(r"^bool MtpDrafter::" + name + r"\(.*?^}\n", self.source, re.S | re.M).group(0)

    def digest(self, text):
        return hashlib.sha256(text.encode()).hexdigest()

    def stock_front_without_observer(self, front):
        front = front.replace(", bool hidden_capture, bool prompt_only)", ")")
        front, n_guard = re.subn(r"^    if \(hidden_capture && .*?^    }\n", "", front, count=1, flags=re.S | re.M)
        front, n_readback = re.subn(r"^        if \(hidden_capture && cudaMemcpyAsync.*?^        }\n", "", front, flags=re.S | re.M)
        self.assertEqual((n_guard, n_readback), (1, 2))
        # The independently tested prompt-only batch has an original NC8 else
        # branch. Select that branch and undo only its extra indentation; keep
        # the pre-batch stock arithmetic hash, rather than blessing a new hash.
        front, n_batch = re.subn(
            r"^        if \(qwen4_mtp_hidden_batch_scope\(.*?^        } else {\n(.*?)^        }\n",
            lambda m: re.sub(r"^    ", "", m.group(1), flags=re.M),
            front, count=1, flags=re.S | re.M)
        self.assertEqual(n_batch, 1)
        return front

    def test_observer_and_optional_batch_preserve_stock_front_and_forward(self):
        front = self.function("record_front")
        self.assertEqual(front.count("cudaMemcpyAsync("), 2)
        self.assertLess(front.index("native_qsa_rms_norm_weighted(Rin_"), front.index("cudaMemcpyAsync(pf_hidden_hn_"))
        self.assertLess(front.index("cudaMemcpyAsync(pf_hidden_hn_"), front.index("for (int c0 = 0;"))
        self.assertLess(front.index("native_mmvq(wt_fc_hidden"), front.index("cudaMemcpyAsync(pf_hidden_h2_"))
        self.assertLess(front.index("cudaMemcpyAsync(pf_hidden_h2_"), front.index("add_streams_broadcast("))
        self.assertEqual(self.digest(self.stock_front_without_observer(front)),
                         "4b230bfb4fef5ba16ef1ed75e76c767d23ae4416b88d7ad487722f24163bb90a")
        forward = self.function("record_forward").replace(", bool hidden_capture)", ")")
        forward = forward.replace(", prefill_stamps, hidden_capture, !full)", ", prefill_stamps)")
        self.assertEqual(self.digest(forward), "78296c8630bdd8ee2ddf1bb155071840414cea46f5868e4906f213c66636cb76")

    def test_stock_source_normalization_does_not_hide_arithmetic_mutation(self):
        front = self.function("record_front")
        bad = front.replace("h2_ + (size_t) c0 * N", "h2_ + (size_t) (c0 + 1) * N", 1)
        self.assertNotEqual(front, bad)
        self.assertNotEqual(self.digest(self.stock_front_without_observer(bad)),
                            "4b230bfb4fef5ba16ef1ed75e76c767d23ae4416b88d7ad487722f24163bb90a")

    def test_normal_graphs_and_grouping_are_unchanged(self):
        hashes = {
            "capture_prefill": "0c78bfa84761975566d938f7cf8831d3a9903ff6bc8b42d4d2011f9b88757490",
            "capture_prefill_dev": "5ae789c3c7d1582fbee3e170b4913652aa48a0e0110b2ef873933b349e3b11e3",
            "capture_round": "077f210882c349009085ac3d5b166a52a1ca3d55adda6020ab65b440444b9869",
            "capture_step": "c633132c20a64f996a8236932d410849e664e4b9ee6867cc5f3f2be17310f793",
            "prepare_prefill": "955195da4edb83de04f54cb76192bfd304804d036ebe23ea6c36967c375f0c61",
            "reserve_prefill": "4d823ce27cc63200751a3e9e5665915a3ae421b79341840f32f1447afdaafa1c",
            "stage_source_R": "a1311ca19b4a86497850992dcf11d764aaa54ce682d238cfaa588fbc47b3c720"}
        for name, expected in hashes.items():
            with self.subTest(name=name):
                self.assertEqual(self.digest(self.function(name)), expected)
        for name, expected in {
            "mtp_prefill_group.hpp": "b6f0368860d6c0f0039374e60e32067940846f7a9ea7c7ade3dcd0f631940543",
            "mtp_prefill_profile.hpp": "4772934517b93869cb6234d4600833aba99759acf4751b7e3b61ab5265dbee0e"}.items():
            self.assertEqual(hashlib.sha256((ROOT / "include/strata/core" / name).read_bytes()).hexdigest(), expected)

    def test_pinned_lifetime_sync_counts_and_async_boundary(self):
        capture = self.function("capture_prefill_profile")
        self.assertLess(capture.index("cudaHostAlloc((void**) &pf_hidden_h2_"), capture.index("cudaStreamBeginCapture("))
        destructor = self.source[self.source.index("MtpDrafter::~MtpDrafter() {"):self.source.index("bool MtpDrafter::load(")]
        self.assertLess(destructor.index("cudaGraphExecDestroy(e)", destructor.index("pf_profile_exec_")),
                        destructor.index("cudaFreeHost(pf_hidden_hn_)"))
        self.assertEqual([self.source.count(x + "(") for x in
                          ("cudaStreamSynchronize", "cudaDeviceSynchronize", "cudaEventSynchronize")], [7, 6, 0])
        prefill = self.function("prefill")
        self.assertIn("const bool profile = pf_profile_mode_ != 0 && sync;", prefill)
        self.assertLess(prefill.index("std::memset(pf_hidden_h2_, 0xff"), prefill.index("cudaGraphLaunch("))
        self.assertEqual(prefill.count("if (!hidden_report()) return false;"), 2)
        async_part = prefill.split("if (!sync) {", 1)[1].split("if (!profile_readback())", 1)[0]
        self.assertNotIn("hidden_report", async_part)
        self.assertNotIn("Synchronize", async_part)
        self.assertNotIn("cuda", (ROOT / "include/strata/core/mtp_hidden_capture.hpp").read_text())


if __name__ == "__main__":
    unittest.main()
