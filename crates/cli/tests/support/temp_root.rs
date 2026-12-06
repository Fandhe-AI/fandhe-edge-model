//! テストが OS の一時領域に作る root。Drop でこの root だけを消し、実行ごとに溜めない（#792）。
//!
//! 作り方は AGENTS.md「テストの一時ディレクトリ」に従う: 推測できない名前で `create_dir`（排他的。
//! Unix は作成時から 0700）し、消すのは作成に成功した root だけ。lib の単体試験・example からも
//! `#[path]` で読む。

use std::collections::hash_map::RandomState;
use std::hash::BuildHasher;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

static SEQ: AtomicUsize = AtomicUsize::new(0);

/// 正準化した `std::env::temp_dir()` の下に作った `<prefix>-<16 桁の 16 進>` のディレクトリ。
pub struct TempRoot(PathBuf);

impl TempRoot {
    /// 新しい root を作る。同名が既にあれば panic し、残ったものを使い回さない。
    pub fn new(prefix: &str) -> Self {
        let parent = std::fs::canonicalize(std::env::temp_dir()).expect("temp dir");
        let key = RandomState::new().hash_one(SEQ.fetch_add(1, Ordering::SeqCst));
        let root = parent.join(format!("{prefix}-{key:016x}"));
        #[cfg(unix)]
        let builder = {
            let mut b = std::fs::DirBuilder::new();
            std::os::unix::fs::DirBuilderExt::mode(&mut b, 0o700);
            b
        };
        #[cfg(not(unix))]
        let builder = std::fs::DirBuilder::new();
        builder.create(&root).expect("fresh temp root");
        Self(root)
    }

    pub fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempRoot {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[cfg(test)]
mod temp_root_tests {
    use super::TempRoot;

    /// #792: 同じ prefix でも別の root を作り、Drop で中身ごと消える。
    #[test]
    fn issue792_temp_root_is_fresh_and_removed_on_drop() {
        let (a, b) = (TempRoot::new("fe-tr"), TempRoot::new("fe-tr"));
        assert_ne!(a.path(), b.path());
        std::fs::create_dir(a.path().join("sub")).expect("sub");
        std::fs::write(a.path().join("sub/f"), b"x").expect("file");
        let (pa, pb) = (a.path().to_path_buf(), b.path().to_path_buf());
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(&pa).expect("meta").permissions().mode();
            assert_eq!(mode & 0o777, 0o700);
        }
        drop(a);
        assert!(!pa.exists());
        assert!(pb.is_dir());
        drop(b);
        assert!(!pb.exists());
    }
}
