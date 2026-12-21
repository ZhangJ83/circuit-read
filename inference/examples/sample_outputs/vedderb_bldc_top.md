# CircuitRead Schematic Report

## Metadata
- Schema: `circuitread-md-v1`
- Source: `vedderb_bldc_top.png`
- Size: `3509 x 2484`
- Checkpoint: `1.0-Mix`
- WeightsSHA256: `eb3292b253f036a3a0931b17981f5ec58cb94ff9e9905601a25da3774e7d8d92`
- Mode: `universal-monochrome-neural-v1`
- Summary: `11 components | 74 terminals | 63 nets | 37 review flags`

## Components
| Ref | Value | Category | Status | Center | Flags |
| --- | --- | --- | --- | --- | --- |
| K1 | SERVO | ic_or_connector | ok | (2235, 1698) | duplicate_pin, region_rescued_ref, unprinted_pin_order |
| P1 | CANBUS | ic_or_connector | ok | (330, 1398) | duplicate_pin, unprinted_pin_order |
| P101 | CANBUS | discrete_2pin | ok | (375, 1170) | unprinted_pin_order |
| P3 | PWR_COMM | ic_or_connector | ok | (375, 1668) | duplicate_pin, unprinted_pin_order |
| R4 | 100n | ic_or_connector | ok | (615, 663) | region_repaired_ref, unprinted_pin_order |
| R5 | 100R if used as | discrete_2pin | ok | (1980, 1668) | unprinted_pin_order |
| R53 | SHUNT | ic_or_connector | ok | (2535, 1458) | duplicate_pin |
| R54 | SHUN1 | ic_or_connector | ok | (2445, 1308) | duplicate_pin, unprinted_pin_order |
| R5_DUP2 | 2k2 | discrete_2pin | ok | (1965, 1728) | duplicate_ref, region_repaired_ref, unprinted_pin_order |
| R6 | 103 | ic_or_connector | ok | (720, 948) | region_rescued_ref, unprinted_pin_order |
| X1A | P101 | ic_or_connector | ok | (352.5, 948) | unprinted_pin_order |

## Terminals
| Ref | Pin | Role | XY | Net | Evidence |
| --- | --- | --- | --- | --- | --- |
| K1 | 1 | printed_pin | (2200, 1661) | #open-K1-1 | body_edge |
| K1 | 2 | printed_pin | (2200, 1691) | #open-K1-2 | body_edge |
| K1 | 2_dup2 | printed_pin | (2200, 1721) | #open-K1-2_dup2 | body_edge |
| K1 | 57 | printed_pin | (2200, 1704) | #open-K1-57 | body_edge |
| K1 | 57_dup2 | printed_pin | (2200, 1734) | #open-K1-57_dup2 | body_edge |
| K1 | C | printed_pin | (2200, 1674) | #open-K1-C | body_edge |
| K1 | P1 | unprinted_pin | (2128, 1667) | #wire-64 | body_edge |
| K1 | P2 | unprinted_pin | (2128, 1697) | #wire-66 | body_edge |
| K1 | P3 | unprinted_pin | (2128, 1727) | GND | body_edge |
| P1 | 2 | printed_pin | (367, 1450) | #open-P1-2 | body_edge |
| P1 | 3 | printed_pin | (436, 1412) | #wire-51 | body_edge |
| P1 | 3_dup2 | printed_pin | (367, 1420) | #open-P1-3_dup2 | body_edge |
| P1 | 3_dup3 | printed_pin | (366, 1435) | #open-P1-3_dup3 | body_edge |
| P1 | 4 | printed_pin | (436, 1382) | HALL2_IN | body_edge |
| P1 | 4_dup2 | printed_pin | (367, 1390) | #open-P1-4_dup2 | body_edge |
| P1 | 4_dup3 | printed_pin | (366, 1465) | #open-P1-4_dup3 | body_edge |
| P1 | 5 | printed_pin | (366, 1315) | #open-P1-5 | body_edge |
| P1 | 5_dup2 | printed_pin | (367, 1360) | #open-P1-5_dup2 | body_edge |
| P1 | 6 | printed_pin | (367, 1330) | #open-P1-6 | body_edge |
| P1 | B1 | printed_pin | (367, 1480) | #open-P1-B1 | body_edge |
| P1 | P1 | unprinted_pin | (436, 1322) | NOT | body_edge |
| P1 | P12 | unprinted_pin | (366, 1405) | #open-P1-P12 | body_edge |
| P1 | P2 | unprinted_pin | (436, 1352) | #wire-47 | body_edge |
| P1 | P5 | unprinted_pin | (436, 1442) | +5V | body_edge |
| P1 | P8 | unprinted_pin | (366, 1345) | #open-P1-P8 | body_edge |
| P1 | VCC | printed_pin | (366, 1375) | #open-P1-VCC | body_edge |
| P101 | 1 | inferred_order | (437, 1157) | #wire-34 | ws_contact |
| P101 | 2 | inferred_order | (437, 1187) | #wire-38 | ws_contact |
| P3 | 2 | printed_pin | (437, 1577) | GND | body_edge |
| P3 | 2_dup2 | printed_pin | (419, 1577) | #open-P3-2_dup2 | body_edge |
| P3 | 3 | printed_pin | (419, 1637) | #open-P3-3 | body_edge |
| P3 | 4 | printed_pin | (419, 1667) | #open-P3-4 | body_edge |
| P3 | 5 | printed_pin | (419, 1697) | #open-P3-5 | body_edge |
| P3 | 6 | printed_pin | (419, 1727) | #open-P3-6 | body_edge |
| P3 | 7 | printed_pin | (436, 1757) | ADC_EXT2 | body_edge |
| P3 | 7_dup2 | printed_pin | (419, 1757) | #open-P3-7_dup2 | body_edge |
| P3 | C | printed_pin | (465, 1727) | RX_SCL | body_edge |
| P3 | P2 | unprinted_pin | (437, 1607) | GND | body_edge |
| P3 | P3 | unprinted_pin | (469, 1667) | #wire-62 | body_edge |
| P3 | P4 | unprinted_pin | (465, 1697) | TX_SDA | body_edge |
| P3 | P8 | unprinted_pin | (419, 1607) | #open-P3-P8 | body_edge |
| R4 | 7 | printed_pin | (538, 677) | GND | body_edge |
| R4 | P1 | unprinted_pin | (538, 647) | V_SUPPLY | body_edge |
| R4 | P2 | unprinted_pin | (691, 647) | COIL1 | body_edge |
| R4 | P4 | unprinted_pin | (691, 677) | COIL1 | body_edge |
| R4 | P5 | unprinted_pin | (553, 722) | GND | body_edge |
| R4 | P6 | unprinted_pin | (676, 722) | #wire-5 | body_edge |
| R5 | 1 | inferred_order | (1903, 1667) | SERVO | ws_contact |
| R5 | 2 | inferred_order | (2056, 1667) | #wire-64 | ws_contact |
| R53 | 3 | printed_pin | (2493, 1487) | #open-R53-3 | body_edge |
| R53 | 4 | printed_pin | (2493, 1427) | #open-R53-4 | body_edge |
| R53 | 7 | printed_pin | (2534, 1380) | H1_LOW | body_edge |
| R53 | 7_dup2 | printed_pin | (2442, 1427) | #wire-53 | body_edge |
| R53 | 7_dup3 | printed_pin | (2534, 1533) | #open-R53-7_dup3 | body_edge |
| R53 | I1 | printed_pin | (2442, 1487) | #wire-56 | body_edge |
| R54 | 3 | printed_pin | (2403, 1277) | #open-R54-3 | body_edge |
| R54 | 7 | printed_pin | (2444, 1231) | #wire-40 | body_edge |
| R54 | 7_dup2 | printed_pin | (2444, 1383) | #open-R54-7_dup2 | body_edge |
| R54 | I1 | printed_pin | (2353, 1337) | #wire-46 | body_edge |
| R54 | P2 | unprinted_pin | (2353, 1277) | #wire-42 | body_edge |
| R54 | P5 | unprinted_pin | (2403, 1337) | #open-R54-P5 | body_edge |
| R5_DUP2 | 1 | inferred_order | (1903, 1727) | #wire-68 | split_pair |
| R5_DUP2 | 2 | inferred_order | (2026, 1727) | GND | split_pair |
| R6 | 04 | printed_pin | (796, 947) | #wire-22 | body_edge |
| R6 | 3 | printed_pin | (796, 917) | USB_DM | body_edge |
| R6 | 9 | printed_pin | (796, 887) | +5V | body_edge |
| R6 | P1 | unprinted_pin | (643, 887) | #wire-14 | body_edge |
| R6 | P3 | unprinted_pin | (643, 917) | #wire-17 | body_edge |
| R6 | P5 | unprinted_pin | (643, 947) | #wire-21 | body_edge |
| X1A | 3 | printed_pin | (436, 917) | #wire-17 | body_edge |
| X1A | P1 | unprinted_pin | (436, 887) | #wire-14 | body_edge |
| X1A | P3 | unprinted_pin | (436, 947) | #wire-21 | body_edge |
| X1A | P4 | unprinted_pin | (436, 1007) | #wire-25 | body_edge |
| X1A | P5 | unprinted_pin | (432, 977) | #open-X1A-P5 | body_edge |

## Nets
### Net: `#open-K1-1` (scope: `anonymous`)
- `K1.1` @(2200, 1661)

### Net: `#open-K1-2` (scope: `anonymous`)
- `K1.2` @(2200, 1691)

### Net: `#open-K1-2_dup2` (scope: `anonymous`)
- `K1.2_dup2` @(2200, 1721)

### Net: `#open-K1-57` (scope: `anonymous`)
- `K1.57` @(2200, 1704)

### Net: `#open-K1-57_dup2` (scope: `anonymous`)
- `K1.57_dup2` @(2200, 1734)

### Net: `#open-K1-C` (scope: `anonymous`)
- `K1.C` @(2200, 1674)

### Net: `#open-P1-2` (scope: `anonymous`)
- `P1.2` @(367, 1450)

### Net: `#open-P1-3_dup2` (scope: `anonymous`)
- `P1.3_dup2` @(367, 1420)

### Net: `#open-P1-3_dup3` (scope: `anonymous`)
- `P1.3_dup3` @(366, 1435)

### Net: `#open-P1-4_dup2` (scope: `anonymous`)
- `P1.4_dup2` @(367, 1390)

### Net: `#open-P1-4_dup3` (scope: `anonymous`)
- `P1.4_dup3` @(366, 1465)

### Net: `#open-P1-5` (scope: `anonymous`)
- `P1.5` @(366, 1315)

### Net: `#open-P1-5_dup2` (scope: `anonymous`)
- `P1.5_dup2` @(367, 1360)

### Net: `#open-P1-6` (scope: `anonymous`)
- `P1.6` @(367, 1330)

### Net: `#open-P1-B1` (scope: `anonymous`)
- `P1.B1` @(367, 1480)

### Net: `#open-P1-P12` (scope: `anonymous`)
- `P1.P12` @(366, 1405)

### Net: `#open-P1-P8` (scope: `anonymous`)
- `P1.P8` @(366, 1345)

### Net: `#open-P1-VCC` (scope: `anonymous`)
- `P1.VCC` @(366, 1375)

### Net: `#open-P3-2_dup2` (scope: `anonymous`)
- `P3.2_dup2` @(419, 1577)

### Net: `#open-P3-3` (scope: `anonymous`)
- `P3.3` @(419, 1637)

### Net: `#open-P3-4` (scope: `anonymous`)
- `P3.4` @(419, 1667)

### Net: `#open-P3-5` (scope: `anonymous`)
- `P3.5` @(419, 1697)

### Net: `#open-P3-6` (scope: `anonymous`)
- `P3.6` @(419, 1727)

### Net: `#open-P3-7_dup2` (scope: `anonymous`)
- `P3.7_dup2` @(419, 1757)

### Net: `#open-P3-P8` (scope: `anonymous`)
- `P3.P8` @(419, 1607)

### Net: `#open-R53-3` (scope: `anonymous`)
- `R53.3` @(2493, 1487)

### Net: `#open-R53-4` (scope: `anonymous`)
- `R53.4` @(2493, 1427)

### Net: `#open-R53-7_dup3` (scope: `anonymous`)
- `R53.7_dup3` @(2534, 1533)

### Net: `#open-R54-3` (scope: `anonymous`)
- `R54.3` @(2403, 1277)

### Net: `#open-R54-7_dup2` (scope: `anonymous`)
- `R54.7_dup2` @(2444, 1383)

### Net: `#open-R54-P5` (scope: `anonymous`)
- `R54.P5` @(2403, 1337)

### Net: `#open-X1A-P5` (scope: `anonymous`)
- `X1A.P5` @(432, 977)

### Net: `#wire-14` (scope: `anonymous`)
- `R6.P1` @(643, 887)
- `X1A.P1` @(436, 887)

### Net: `#wire-17` (scope: `anonymous`)
- `R6.P3` @(643, 917)
- `X1A.3` @(436, 917)

### Net: `#wire-21` (scope: `anonymous`)
- `R6.P5` @(643, 947)
- `X1A.P3` @(436, 947)

### Net: `#wire-22` (scope: `anonymous`)
- `R6.04` @(796, 947)

### Net: `#wire-25` (scope: `anonymous`)
- `X1A.P4` @(436, 1007)

### Net: `#wire-34` (scope: `anonymous`)
- `P101.1` @(437, 1157)

### Net: `#wire-38` (scope: `anonymous`)
- `P101.2` @(437, 1187)

### Net: `#wire-40` (scope: `anonymous`)
- `R54.7` @(2444, 1231)

### Net: `#wire-42` (scope: `anonymous`)
- `R54.P2` @(2353, 1277)

### Net: `#wire-46` (scope: `anonymous`)
- `R54.I1` @(2353, 1337)

### Net: `#wire-47` (scope: `anonymous`)
- `P1.P2` @(436, 1352)

### Net: `#wire-5` (scope: `anonymous`)
- `R4.P6` @(676, 722)

### Net: `#wire-51` (scope: `anonymous`)
- `P1.3` @(436, 1412)

### Net: `#wire-53` (scope: `anonymous`)
- `R53.7_dup2` @(2442, 1427)

### Net: `#wire-56` (scope: `anonymous`)
- `R53.I1` @(2442, 1487)

### Net: `#wire-62` (scope: `anonymous`)
- `P3.P3` @(469, 1667)

### Net: `#wire-64` (scope: `anonymous`)
- `K1.P1` @(2128, 1667)
- `R5.2` @(2056, 1667)

### Net: `#wire-66` (scope: `anonymous`)
- `K1.P2` @(2128, 1697)

### Net: `#wire-68` (scope: `anonymous`)
- `R5_DUP2.1` @(1903, 1727)

### Net: `V_SUPPLY` (scope: `global`)
- `R4.P1` @(538, 647)

### Net: `ADC_EXT2` (scope: `local`)
- `P3.7` @(436, 1757)

### Net: `COIL1` (scope: `local`)
- `R4.P2` @(691, 647)
- `R4.P4` @(691, 677)

### Net: `H1_LOW` (scope: `local`)
- `R53.7` @(2534, 1380)

### Net: `HALL2_IN` (scope: `local`)
- `P1.4` @(436, 1382)

### Net: `RX_SCL` (scope: `local`)
- `P3.C` @(465, 1727)

### Net: `SERVO` (scope: `local`)
- `R5.1` @(1903, 1667)

### Net: `TX_SDA` (scope: `local`)
- `P3.P4` @(465, 1697)

### Net: `USB_DM` (scope: `local`)
- `R6.3` @(796, 917)

### Net: `+5V` (scope: `power`)
- `P1.P5` @(436, 1442)
- `R6.9` @(796, 887)

### Net: `GND` (scope: `power`)
- `K1.P3` @(2128, 1727)
- `P3.2` @(437, 1577)
- `P3.P2` @(437, 1607)
- `R4.7` @(538, 677)
- `R4.P5` @(553, 722)
- `R5_DUP2.2` @(2026, 1727)

### Net: `NOT` (scope: `power`)
- `P1.P1` @(436, 1322)

## Review Flags
- `[region_repaired_ref]` `R4`: Auto-detected ic_or_connector (ok) value='100n'
- `[unprinted_pin_order]` `R4`: Auto-detected ic_or_connector (ok) value='100n'
- `[unprinted_pin_order]` `X1A`: Auto-detected ic_or_connector (ok) value='P101'
- `[region_rescued_ref]` `R6`: Auto-detected ic_or_connector (ok) value='103'
- `[unprinted_pin_order]` `R6`: Auto-detected ic_or_connector (ok) value='103'
- `[duplicate_pin]` `R54`: Auto-detected ic_or_connector (ok) value='SHUN1'
- `[unprinted_pin_order]` `R54`: Auto-detected ic_or_connector (ok) value='SHUN1'
- `[duplicate_pin]` `P1`: Auto-detected ic_or_connector (ok) value='CANBUS'
- `[unprinted_pin_order]` `P1`: Auto-detected ic_or_connector (ok) value='CANBUS'
- `[duplicate_pin]` `R53`: Auto-detected ic_or_connector (ok) value='SHUNT'
- `[duplicate_pin]` `P3`: Auto-detected ic_or_connector (ok) value='PWR_COMM'
- `[unprinted_pin_order]` `P3`: Auto-detected ic_or_connector (ok) value='PWR_COMM'
- `[duplicate_pin]` `K1`: Auto-detected ic_or_connector (ok) value='SERVO'
- `[region_rescued_ref]` `K1`: Auto-detected ic_or_connector (ok) value='SERVO'
- `[unprinted_pin_order]` `K1`: Auto-detected ic_or_connector (ok) value='SERVO'
- `[unprinted_pin_order]` `P101`: Auto-detected discrete_2pin (ok) value='CANBUS'
- `[unprinted_pin_order]` `R5`: Auto-detected discrete_2pin (ok) value='100R if used as'
- `[duplicate_ref]` `R5_DUP2`: Auto-detected discrete_2pin (ok) value='2k2'
- `[region_repaired_ref]` `R5_DUP2`: Auto-detected discrete_2pin (ok) value='2k2'
- `[unprinted_pin_order]` `R5_DUP2`: Auto-detected discrete_2pin (ok) value='2k2'
- `[conflicting_net_labels]` `wire_group_1`: Multiple labels observed on same wire: ['GND', 'NOT'] (selected 'GND')
- `[conflicting_net_labels]` `wire_group_4`: Multiple labels observed on same wire: ['GND', 'NOT'] (selected 'GND')
- `[conflicting_net_labels]` `wire_group_26`: Multiple labels observed on same wire: ['GND', 'NOT'] (selected 'GND')
- `[conflicting_net_labels]` `wire_group_37`: Multiple labels observed on same wire: ['1V', 'GND', 'H2-LOW', 'H2_LOW'] (selected 'GND')
- `[conflicting_net_labels]` `wire_group_57`: Multiple labels observed on same wire: ['GND', 'NOT', 'ground', 'n g'] (selected 'GND')
- `[conflicting_net_labels]` `wire_group_58`: Multiple labels observed on same wire: ['GND', 'NOT'] (selected 'GND')
- `[conflicting_net_labels]` `wire_group_59`: Multiple labels observed on same wire: ['+5V', 'GND'] (selected 'GND')
- `[conflicting_net_labels]` `wire_group_60`: Multiple labels observed on same wire: ['GND', 'VCC'] (selected 'GND')
- `[conflicting_net_labels]` `wire_group_69`: Multiple labels observed on same wire: ['GND', 'NOT'] (selected 'GND')
- `[conflicting_net_labels]` `wire_group_62`: Multiple labels observed on same wire: ['ADC', 'ADC_EXT'] (selected '#wire-62')
- `[conflicting_net_labels]` `wire_group_40`: Multiple labels observed on same wire: ['H3 LOW', 'H3_LOW'] (selected '#wire-40')
- `[conflicting_net_labels]` `wire_group_30`: Multiple labels observed on same wire: ['CH1_VS', 'H2-VS'] (selected '#wire-30')
- `[conflicting_net_labels]` `wire_group_24`: Multiple labels observed on same wire: ['M H3', 'M_L3'] (selected '#wire-24')
- `[conflicting_net_labels]` `wire_group_16`: Multiple labels observed on same wire: ['M-H2', 'M_L2'] (selected '#wire-16')
- `[conflicting_net_labels]` `wire_group_20`: Multiple labels observed on same wire: ['M_H3', 'M_L3'] (selected '#wire-20')
- `[conflicting_net_labels]` `wire_group_12`: Multiple labels observed on same wire: ['M_H2', 'M_L2'] (selected '#wire-12')
- `[conflicting_net_labels]` `wire_group_8`: Multiple labels observed on same wire: ['M-H1', 'M_H1', 'M_L1'] (selected '#wire-8')
