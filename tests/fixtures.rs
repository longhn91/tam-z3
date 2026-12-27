use tam_z3::{Version, ZError, ZTable};

#[test]
fn ztab3_fixture_matches_official_fingerprint() {
    let bytes = include_bytes!("fixtures/small.z3");
    let expected = u64::from_str_radix(include_str!("fixtures/small.fingerprint").trim(), 16).unwrap();
    let table = ZTable::open(bytes).expect("open ZTAB3");
    assert_eq!(table.version(), Version::Ztab3);
    assert_eq!(table.width(), 128);
    assert_eq!(table.fingerprint().unwrap(), expected);

    // Bounds checks
    let mut small_buf = [0.0f32; 16];
    assert_eq!(
        table.decode_row(0, &mut small_buf),
        Err(ZError::BufferTooSmall { needed: 128, actual: 16 })
    );
    let mut ok_buf = [0.0f32; 128];
    assert_eq!(
        table.decode_row(table.rows(), &mut ok_buf),
        Err(ZError::RowOutOfRange { row: table.rows(), rows: table.rows() })
    );
}

#[test]
fn ztab4_fixture_matches_official_fingerprint() {
    let bytes = include_bytes!("fixtures/small4.z3");
    let expected = u64::from_str_radix(include_str!("fixtures/small4.fingerprint").trim(), 16).unwrap();
    let table = ZTable::open(bytes).expect("open ZTAB4");
    assert_eq!(table.version(), Version::Ztab4);
    assert_eq!(table.width(), 128);
    assert_eq!(table.fingerprint().unwrap(), expected);
}

#[test]
fn ztab5_fixture_matches_official_fingerprint() {
    let bytes = include_bytes!("fixtures/small5.z3");
    let expected = u64::from_str_radix(include_str!("fixtures/small5.fingerprint").trim(), 16).unwrap();
    let table = ZTable::open(bytes).expect("open ZTAB5");
    assert_eq!(table.version(), Version::Ztab5);
    assert_eq!(table.fingerprint().unwrap(), expected);
}

#[test]
fn rejects_truncated_fixture() {
    let bytes = include_bytes!("fixtures/small.z3");
    assert!(matches!(
        ZTable::open(&bytes[..bytes.len() - 1]),
        Err(ZError::IncompleteFile { .. })
    ));
}
