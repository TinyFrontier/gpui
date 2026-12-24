use core_foundation::data::CFData;
use gpui_util::collections::FxHashMap;
use skrifa::raw::{
    FontData, FontRead, ReadError,
    collections::IntSet,
    tables::{
        aat::LookupU16,
        gdef::Gdef,
        gpos::{CursivePos, Gpos, PairPos, PositionSubtables, SinglePos, ValueFormat},
        gsub::{
            AlternateSubst, Gsub, LigatureSubst, MultipleSubst, ReverseChainSingleSubst,
            SubstitutionSubtables,
        },
        kern::{self, Kern},
        kerx::{self, Kerx},
        layout::{ChainedSequenceContext, ClassDef, CoverageTable, LookupFlag, SequenceContext},
        morx::{self, Morx},
    },
    types::{BigEndian, GlyphId, GlyphId16, Scalar},
};

type Crosses = Result<bool, ReadError>;

const MAX_STATE_CELLS: usize = 1 << 16;
const MAX_LOOKUPS: u16 = 10_000;
const MARK_CLASS: u32 = 3;
const NO_LOOKUP: u16 = 0xffff;
const OUT_OF_BOUNDS_CLASS: u16 = 1;
const PUSH: u16 = 0x8000;
const DONT_ADVANCE: u16 = 0x4000;
const LIGATE: u16 = 0x2000;
const LAST_ACTION: u32 = 0x8000_0000;

pub(super) fn rules_may_cross_spaces(
    table: impl Fn(&[u8; 4]) -> Option<CFData>,
    space: u16,
    glyphs: impl Iterator<Item = u32>,
) -> bool {
    let glyphs = glyphs.map(GlyphId::new).collect();
    rules_cross_spaces(table, GlyphId16::new(space), glyphs).unwrap_or(true)
}

fn rules_cross_spaces(
    table: impl Fn(&[u8; 4]) -> Option<CFData>,
    space: GlyphId16,
    glyphs: IntSet<GlyphId>,
) -> Crosses {
    if table(b"mort").is_some() {
        return Ok(true);
    }
    let definitions = table(b"GDEF");
    let classes = match &definitions {
        Some(data) => Gdef::read(FontData::new(data.bytes()))?.glyph_class_def(),
        None => None,
    }
    .transpose()?;
    let skips = |flag: LookupFlag, spaces: &[GlyphId16]| {
        spaces.iter().any(|&space| {
            let class = classes.as_ref().map_or(0, |classes| classes.get(space));
            class == MARK_CLASS || (1 << class.clamp(1, 4)) & 0b0110 & flag.to_bits() != 0
        })
    };
    if let Some(data) = table(b"GSUB")
        && substitutions_cross(
            &Gsub::read(FontData::new(data.bytes()))?,
            space,
            glyphs,
            skips,
        )?
    {
        return Ok(true);
    }
    let spaces = &[space];
    let skips_space = |flag| skips(flag, spaces);
    if let Some(data) = table(b"GPOS") {
        let lookups = Gpos::read(FontData::new(data.bytes()))?.lookup_list()?;
        if any(lookups.lookups().iter(), |lookup| {
            Ok(match lookup.subtables()? {
                PositionSubtables::MarkToBase(_)
                | PositionSubtables::MarkToLig(_)
                | PositionSubtables::MarkToMark(_) => false,
                subtables => {
                    skips_space(lookup.lookup_flag()) || positioning_crosses(subtables, spaces)?
                }
            })
        })? {
            return Ok(true);
        }
    }
    if let Some(data) = table(b"morx") {
        let chains = Morx::read(FontData::new(data.bytes()))?.chains();
        if any(chains.iter(), |chain| {
            any(chain.subtables().iter(), |subtable| {
                state_machine_crosses(subtable.kind()?, space)
            })
        })? {
            return Ok(true);
        }
    }
    if let Some(data) = table(b"kerx") {
        let subtables = Kerx::read(FontData::new(data.bytes()))?.subtables();
        if any(subtables.iter(), |subtable| {
            Ok(subtable.is_cross_stream()
                || matches!(
                    subtable.kind()?,
                    kerx::SubtableKind::Format1(_) | kerx::SubtableKind::Format4(_)
                ))
        })? {
            return Ok(true);
        }
    }
    if let Some(data) = table(b"kern") {
        let kern = Kern::read(FontData::new(data.bytes()))?;
        return any(kern.subtables(), |subtable| {
            Ok(subtable.is_cross_stream()
                || matches!(subtable.kind()?, kern::SubtableKind::Format1(_)))
        });
    }
    Ok(false)
}

fn any<T>(
    items: impl Iterator<Item = Result<T, ReadError>>,
    mut crosses: impl FnMut(T) -> Crosses,
) -> Crosses {
    for item in items {
        if crosses(item?)? {
            return Ok(true);
        }
    }
    Ok(false)
}

fn substitutions_cross(
    gsub: &Gsub,
    space: GlyphId16,
    mut glyphs: IntSet<GlyphId>,
    skips: impl Fn(LookupFlag, &[GlyphId16]) -> bool,
) -> Crosses {
    let lookups = gsub.lookup_list()?;
    if lookups.lookup_count() > MAX_LOOKUPS {
        return Ok(true);
    }
    let mut swaps = IntSet::empty();
    let mut without_context = IntSet::empty();
    for (ix, lookup) in (0..).zip(lookups.lookups().iter()) {
        match lookup?.subtables()? {
            SubstitutionSubtables::Contextual(_) | SubstitutionSubtables::ChainContextual(_) => {}
            subtables => {
                without_context.insert(ix);
                if let SubstitutionSubtables::Single(_) = subtables {
                    swaps.insert(ix);
                }
            }
        }
    }
    let mut spaces = IntSet::from_iter([GlyphId::from(space)]);
    add_substitutes(gsub, &swaps, &mut spaces)?;
    add_substitutes(gsub, &without_context, &mut glyphs)?;
    let spaces = spaces.iter().map(GlyphId16::try_from);
    let Ok(spaces) = spaces.collect::<Result<Vec<_>, _>>() else {
        return Ok(true);
    };
    for (ix, lookup) in (0..).zip(lookups.lookups().iter()) {
        let mut reachable = IntSet::from_iter([ix]);
        gsub.closure_lookups(&glyphs, &mut reachable)?;
        let lookup = lookup?;
        if reachable.contains(ix)
            && (skips(lookup.lookup_flag(), &spaces)
                || substitution_reads(lookup.subtables()?, &spaces)?)
        {
            return Ok(true);
        }
    }
    Ok(false)
}

fn add_substitutes(
    gsub: &Gsub,
    lookups: &IntSet<u16>,
    glyphs: &mut IntSet<GlyphId>,
) -> Result<(), ReadError> {
    let mut count = 0;
    while count != glyphs.len() {
        count = glyphs.len();
        gsub.closure_glyphs(lookups, glyphs)?;
    }
    Ok(())
}

fn substitution_reads(subtables: SubstitutionSubtables, spaces: &[GlyphId16]) -> Crosses {
    match subtables {
        SubstitutionSubtables::Multiple(subtables) => any(subtables.iter(), |table| match table {
            MultipleSubst::Format1(table) => covers(table.coverage(), spaces),
            _ => Ok(true),
        }),
        SubstitutionSubtables::Alternate(subtables) => any(subtables.iter(), |table| match table {
            AlternateSubst::Format1(table) => covers(table.coverage(), spaces),
            _ => Ok(true),
        }),
        SubstitutionSubtables::Ligature(subtables) => any(subtables.iter(), |table| {
            let LigatureSubst::Format1(table) = table else {
                return Ok(true);
            };
            Ok(covers(table.coverage(), spaces)?
                || any(table.ligature_sets().iter(), |set| {
                    any(set.ligatures().iter(), |ligature| {
                        Ok(contains(ligature.component_glyph_ids(), spaces))
                    })
                })?)
        }),
        SubstitutionSubtables::Contextual(subtables) => {
            any(subtables.iter(), |context| context_reads(context, spaces))
        }
        SubstitutionSubtables::ChainContextual(subtables) => any(subtables.iter(), |context| {
            chained_context_reads(context, spaces)
        }),
        SubstitutionSubtables::Reverse(subtables) => any(subtables.iter(), |table| {
            let ReverseChainSingleSubst::Format1(table) = table else {
                return Ok(true);
            };
            Ok(covers(table.coverage(), spaces)?
                || any_covers(table.backtrack_coverages().iter(), spaces)?
                || any_covers(table.lookahead_coverages().iter(), spaces)?)
        }),
        _ => Ok(false),
    }
}

fn positioning_crosses(subtables: PositionSubtables, spaces: &[GlyphId16]) -> Crosses {
    let moves = |format: ValueFormat| {
        !(ValueFormat::X_ADVANCE | ValueFormat::X_ADVANCE_DEVICE).contains(format)
    };
    match subtables {
        PositionSubtables::Single(subtables) => any(subtables.iter(), |subtable| {
            let (coverage, format) = match subtable {
                SinglePos::Format1(table) => (table.coverage(), table.value_format()),
                SinglePos::Format2(table) => (table.coverage(), table.value_format()),
                _ => return Ok(true),
            };
            Ok(moves(format) && covers(coverage, spaces)?)
        }),
        PositionSubtables::Pair(subtables) => any(subtables.iter(), |subtable| match subtable {
            PairPos::Format1(table) => {
                if moves(table.value_format1()) && covers(table.coverage(), spaces)? {
                    return Ok(true);
                }
                if table.value_format2().is_empty() {
                    return Ok(false);
                }
                any(table.pair_sets().iter(), |set| {
                    any(set.pair_value_records().iter(), |pair| {
                        Ok(spaces.contains(&pair.second_glyph()))
                    })
                })
            }
            PairPos::Format2(table) => Ok(!table.value_format2().is_empty()
                || moves(table.value_format1()) && covers(table.coverage(), spaces)?),
            _ => Ok(true),
        }),
        PositionSubtables::Cursive(subtables) => any(subtables.iter(), |subtable| {
            let CursivePos::Format1(subtable) = subtable else {
                return Ok(true);
            };
            covers(subtable.coverage(), spaces)
        }),
        PositionSubtables::Contextual(subtables) => {
            any(subtables.iter(), |context| context_reads(context, spaces))
        }
        PositionSubtables::ChainContextual(subtables) => any(subtables.iter(), |context| {
            chained_context_reads(context, spaces)
        }),
        _ => Ok(false),
    }
}

fn context_reads(context: SequenceContext, spaces: &[GlyphId16]) -> Crosses {
    match context {
        SequenceContext::Format1(context) => Ok(covers(context.coverage(), spaces)?
            || any(context.seq_rule_sets().iter().flatten(), |set| {
                any(set.seq_rules().iter(), |rule| {
                    Ok(contains(rule.input_sequence(), spaces))
                })
            })?),
        SequenceContext::Format2(context) => {
            let input = classes_of(context.class_def(), spaces)?;
            Ok(covers(context.coverage(), spaces)?
                || any(context.class_seq_rule_sets().iter().flatten(), |set| {
                    any(set.class_seq_rules().iter(), |rule| {
                        Ok(contains(rule.input_sequence(), &input))
                    })
                })?)
        }
        SequenceContext::Format3(context) => any_covers(context.coverages().iter(), spaces),
        _ => Ok(true),
    }
}

fn chained_context_reads(context: ChainedSequenceContext, spaces: &[GlyphId16]) -> Crosses {
    match context {
        ChainedSequenceContext::Format1(context) => Ok(covers(context.coverage(), spaces)?
            || any(context.chained_seq_rule_sets().iter().flatten(), |set| {
                any(set.chained_seq_rules().iter(), |rule| {
                    Ok(contains(rule.backtrack_sequence(), spaces)
                        || contains(rule.input_sequence(), spaces)
                        || contains(rule.lookahead_sequence(), spaces))
                })
            })?),
        ChainedSequenceContext::Format2(context) => {
            let before = classes_of(context.backtrack_class_def(), spaces)?;
            let input = classes_of(context.input_class_def(), spaces)?;
            let after = classes_of(context.lookahead_class_def(), spaces)?;
            let sets = context.chained_class_seq_rule_sets();
            Ok(covers(context.coverage(), spaces)?
                || any(sets.iter().flatten(), |set| {
                    any(set.chained_class_seq_rules().iter(), |rule| {
                        Ok(contains(rule.backtrack_sequence(), &before)
                            || contains(rule.input_sequence(), &input)
                            || contains(rule.lookahead_sequence(), &after))
                    })
                })?)
        }
        ChainedSequenceContext::Format3(context) => {
            Ok(any_covers(context.backtrack_coverages().iter(), spaces)?
                || any_covers(context.input_coverages().iter(), spaces)?
                || any_covers(context.lookahead_coverages().iter(), spaces)?)
        }
        _ => Ok(true),
    }
}

fn covers(coverage: Result<CoverageTable, ReadError>, spaces: &[GlyphId16]) -> Crosses {
    let coverage = coverage?;
    Ok(spaces.iter().any(|&space| coverage.get(space).is_some()))
}

fn any_covers<'a>(
    coverages: impl Iterator<Item = Result<CoverageTable<'a>, ReadError>>,
    spaces: &[GlyphId16],
) -> Crosses {
    any(coverages, |coverage| covers(Ok(coverage), spaces))
}

fn classes_of(
    classes: Result<ClassDef, ReadError>,
    spaces: &[GlyphId16],
) -> Result<Vec<u16>, ReadError> {
    let classes = classes?;
    Ok(spaces
        .iter()
        .map(|&space| classes.get(space) as u16)
        .collect())
}

fn contains<T: PartialEq + Scalar>(sequence: &[BigEndian<T>], spaces: &[T]) -> bool {
    sequence.iter().any(|value| spaces.contains(&value.get()))
}

struct Step {
    next: i32,
    flags: u16,
    acts: bool,
    stack: Option<usize>,
}

fn state_machine_crosses(subtable: morx::SubtableKind, space: GlyphId16) -> Crosses {
    let class = |classes: &LookupU16| classes.value(space.to_u16()).unwrap_or(OUT_OF_BOUNDS_CLASS);
    match subtable {
        morx::SubtableKind::NonContextual(glyphs) => Ok(glyphs
            .value(space.to_u16())
            .is_ok_and(|glyph| glyph != space.to_u16())),
        morx::SubtableKind::Contextual(table) => {
            let table = table.state_table;
            let space_class = class(&table.class_table);
            states_cross(space_class, table.n_classes, |state, class, marks| {
                let entry = table.entry(state, class)?;
                let changes_mark = entry.payload.mark_index.get() != NO_LOOKUP;
                let marks_after = if entry.flags & PUSH != 0 { 1 } else { marks };
                Ok(Step {
                    next: entry.new_state,
                    flags: entry.flags,
                    acts: changes_mark || entry.payload.current_index.get() != NO_LOOKUP,
                    stack: (!changes_mark || marks > 0).then_some(marks_after),
                })
            })
        }
        morx::SubtableKind::Ligature(table) => {
            let actions = table.ligature_actions;
            let table = table.state_table;
            let space_class = class(&table.class_table);
            states_cross(space_class, table.n_classes, |state, class, stack| {
                let entry = table.entry(state, class)?;
                let acts = entry.flags & LIGATE != 0;
                let pushes = entry.flags & (PUSH | DONT_ADVANCE) == PUSH;
                let mut stack = Some(stack + usize::from(pushes));
                if acts {
                    let last = actions
                        .iter()
                        .skip(entry.payload.get().into())
                        .position(|action| action.get() & LAST_ACTION != 0);
                    let used = last.ok_or(ReadError::OutOfBounds)?;
                    stack = stack
                        .filter(|&stack| stack > used)
                        .map(|stack| stack - used);
                }
                Ok(Step {
                    next: entry.new_state,
                    flags: entry.flags,
                    acts,
                    stack,
                })
            })
        }
        _ => Ok(true),
    }
}

fn states_cross(
    space_class: u16,
    class_count: usize,
    step: impl Fn(i32, u16, usize) -> Result<Step, ReadError>,
) -> Crosses {
    let start = step(0, space_class, 0)?.next;
    let mut stacks = FxHashMap::from_iter([(0, 0), (start, 0)]);
    let mut pending = vec![0, start];
    while let Some(state) = pending.pop() {
        if stacks.len() * class_count > MAX_STATE_CELLS {
            return Ok(true);
        }
        let mut at_space = step(state, space_class, 0)?;
        if at_space.flags & (PUSH | DONT_ADVANCE) == DONT_ADVANCE && !at_space.acts {
            at_space = step(at_space.next, space_class, 0)?;
        }
        if at_space.next != start || at_space.flags & (PUSH | DONT_ADVANCE) != 0 || at_space.acts {
            return Ok(true);
        }
        let stack = stacks[&state];
        for class in 0..class_count {
            let step = step(state, class as u16, stack)?;
            let Some(stack) = step.stack else {
                return Ok(true);
            };
            if stacks.get(&step.next).is_none_or(|&least| stack < least) {
                stacks.insert(step.next, stack);
                pending.push(step.next);
            }
        }
    }
    Ok(false)
}

#[cfg(test)]
mod tests {
    use super::*;

    const A: u16 = 1;
    const SPACE: u16 = 2;
    const B: u16 = 3;

    const C: u16 = 4;
    const X: u16 = 5;
    const Y: u16 = 6;

    fn crosses_with(tables: &[(&[u8; 4], &[u16])]) -> bool {
        let table = |tag: &[u8; 4]| {
            let (_, table) = tables.iter().find(|(other, _)| *other == tag)?;
            let bytes: Vec<u8> = table.iter().flat_map(|value| value.to_be_bytes()).collect();
            Some(CFData::from_buffer(&bytes))
        };
        let glyphs = [A, SPACE, B].map(GlyphId::from).into_iter().collect();
        rules_cross_spaces(table, GlyphId16::new(SPACE), glyphs).unwrap()
    }

    fn crosses(tag: &[u8; 4], table: &[u16]) -> bool {
        crosses_with(&[(tag, table)])
    }

    fn lookups(lookups: &[(u16, u16, &[u16])]) -> Vec<u16> {
        let mut table = vec![1, 0, 0, 0, 10, lookups.len() as u16];
        let mut offset = 2 + 2 * lookups.len();
        for (_, _, subtable) in lookups {
            table.push(offset as u16);
            offset += 8 + 2 * subtable.len();
        }
        for (kind, flag, subtable) in lookups {
            table.extend([*kind, *flag, 1, 8]);
            table.extend(*subtable);
        }
        table
    }

    fn substitutions(list: &[(u16, &[u16])]) -> bool {
        let list: Vec<_> = list
            .iter()
            .map(|(kind, table)| (*kind, 0, *table))
            .collect();
        crosses(b"GSUB", &lookups(&list))
    }

    fn positioning(kind: u16, subtable: &[u16]) -> bool {
        crosses(b"GPOS", &lookups(&[(kind, 0, subtable)]))
    }

    fn single(from: u16, to: u16) -> [u16; 7] {
        [2, 8, 1, to, 1, 1, from]
    }

    fn ligature(first: u16, second: u16) -> [u16; 12] {
        [1, 8, 1, 14, 1, 1, first, 1, 4, C, 2, second]
    }

    #[test]
    fn test_rules_must_not_carry_glyphs_across_a_space() {
        let space_before_b = [3, 0, 1, 18, 1, 24, 1, 0, 3, 1, 1, SPACE, 1, 1, B];
        let a_before_x = [3, 0, 1, 18, 1, 24, 1, 0, 4, 1, 1, A, 1, 1, X];
        assert!(substitutions(&[
            (6, &space_before_b),
            (6, &a_before_x),
            (1, &single(X, SPACE)),
            (1, &single(SPACE, X)),
            (1, &single(A, C)),
        ]));
        assert!(substitutions(&[
            (1, &single(SPACE, X)),
            (4, &ligature(A, X)),
            (1, &single(X, SPACE)),
        ]));
        let space_after_a = [3, 1, 18, 1, 24, 0, 1, 0, 3, 1, 1, A, 1, 1, SPACE];
        assert!(substitutions(&[
            (6, &space_after_a),
            (4, &ligature(X, B)),
            (1, &single(X, SPACE)),
            (1, &single(SPACE, X)),
        ]));
    }

    #[test]
    fn test_spaces_can_only_be_swapped() {
        assert!(!substitutions(&[(1, &single(SPACE, X))]));
        assert!(!substitutions(&[(1, &single(A, SPACE))]));
        let swaps = [single(X, Y), single(SPACE, X)];
        let swaps = [(1, &swaps[0][..]), (1, &swaps[1][..])];
        assert!(!substitutions(&[swaps[0], swaps[1], (4, &ligature(A, B))]));
        assert!(substitutions(&[swaps[0], swaps[1], (4, &ligature(A, Y))]));
        assert!(substitutions(&[swaps[0], swaps[1], (4, &ligature(Y, A))]));
        let extension = [1, 1, 0, 8, 2, 8, 1, X, 1, 1, SPACE];
        assert!(!substitutions(&[(7, &extension)]));
        assert!(substitutions(&[(7, &extension), (4, &ligature(A, X))]));
        for kind in [2, 3] {
            let subtable = |glyph| [1, 8, 1, 14, 1, 1, glyph, 1, C];
            assert!(!substitutions(&[(kind, &subtable(A))]));
            assert!(substitutions(&[(kind, &subtable(SPACE))]));
        }
        assert!(!substitutions(&[(4, &ligature(A, B))]));
        assert!(substitutions(&[(4, &ligature(A, SPACE))]));
    }

    #[test]
    fn test_only_reachable_lookups_count() {
        let reads_space = ligature(X, SPACE);
        assert!(!substitutions(&[(4, &reads_space)]));
        assert!(substitutions(&[(4, &reads_space), (1, &single(A, X))]));
        let mut chain: Vec<_> = (0..40).map(|ix| single(100 + ix, 101 + ix)).collect();
        chain.extend([single(140, X), single(A, 100)]);
        let mut list: Vec<(u16, &[u16])> = vec![(4, &reads_space)];
        list.extend(chain.iter().rev().map(|table| (1, &table[..])));
        assert!(substitutions(&list));
        let mut many = vec![1, 0, 0, 0, 10, MAX_LOOKUPS + 1];
        many.resize(6 + usize::from(MAX_LOOKUPS) + 1, 0);
        assert!(crosses(b"GSUB", &many));
    }

    #[test]
    fn test_lookups_must_not_skip_spaces() {
        let ligature = ligature(A, B);
        assert!(!crosses(b"GSUB", &lookups(&[(4, 0b1000, &ligature)])));
        assert!(crosses(b"GSUB", &lookups(&[(4, 0b0010, &ligature)])));
        let classes = |glyph, class| [1, 0, 12, 0, 0, 0, 1, glyph, 1, class];
        let with_class = |class, flag| {
            let rules = lookups(&[(4, flag, &ligature)]);
            crosses_with(&[(b"GSUB", &rules), (b"GDEF", &classes(SPACE, class))])
        };
        assert!(!with_class(1, 0b0100));
        assert!(with_class(2, 0b0100));
        assert!(!with_class(2, 0b0010));
        assert!(with_class(3, 0));
        let swapped = lookups(&[(1, 0, &single(SPACE, X)), (4, 0, &ligature)]);
        assert!(crosses_with(&[
            (b"GSUB", &swapped),
            (b"GDEF", &classes(X, 3))
        ]));

        let pair = [1, 12, 4, 0, 1, 18, 1, 1, A, 1, B, 5];
        assert!(!crosses(b"GPOS", &lookups(&[(2, 0b1000, &pair)])));
        assert!(crosses(b"GPOS", &lookups(&[(2, 0b0010, &pair)])));
        assert!(!crosses(b"GPOS", &lookups(&[(4, 0b0110, &[1])])));
    }

    #[test]
    fn test_contexts_must_not_read_a_space() {
        let glyphs = |first, rule: &[u16]| [&[1, 8, 1, 14, 1, 1, first, 1, 4], rule].concat();
        let by_class = |first, classes: [u16; 6], rule: &[u16]| {
            [
                &[2, 16, 22, 4, 34, 34, 34, 34, 1, 1, first],
                &classes[..],
                &[1, 4],
                rule,
            ]
            .concat()
        };
        let classes = [1, 1, 3, 1, 2, 3];
        let space_has_no_class = [1, 1, 3, 1, 0, 3];
        let covered = |first, second| vec![3, 2, 0, 10, 16, 1, 1, first, 1, 1, second];
        for (reads, context) in [
            (false, glyphs(A, &[2, 0, B])),
            (true, glyphs(A, &[2, 0, SPACE])),
            (true, glyphs(SPACE, &[2, 0, B])),
            (false, by_class(A, classes, &[2, 0, 3])),
            (true, by_class(A, classes, &[2, 0, 2])),
            (true, by_class(SPACE, classes, &[2, 0, 3])),
            (true, by_class(A, space_has_no_class, &[2, 0, 0])),
            (false, covered(A, B)),
            (true, covered(A, SPACE)),
            (true, covered(SPACE, B)),
        ] {
            assert_eq!(substitutions(&[(5, &context)]), reads, "{context:?}");
            assert_eq!(positioning(7, &context), reads, "{context:?}");
        }
    }

    #[test]
    fn test_chained_contexts_must_not_read_a_space() {
        let glyphs = |first, rule: &[u16]| [&[1, 8, 1, 14, 1, 1, first, 1, 4], rule].concat();
        let by_class = |first, last_class, rule: &[u16]| {
            let classes = [1, 1, 3, 1, 2, 3];
            let after = [1, 1, 3, 1, last_class, 3];
            let header = [2, 20, 26, 38, 50, 4, 62, 62, 62, 62, 1, 1, first];
            [&header, &classes[..], &classes, &after, &[1, 4], rule].concat()
        };
        let covered = |glyphs: [u16; 3]| {
            let [before, input, after] = glyphs.map(|glyph| [1, 1, glyph]);
            [&[3, 1, 16, 1, 22, 1, 28, 0], &before[..], &input, &after].concat()
        };
        for (reads, context) in [
            (false, glyphs(A, &[1, B, 2, B, 1, B, 0])),
            (true, glyphs(A, &[1, SPACE, 2, B, 1, B, 0])),
            (true, glyphs(A, &[1, B, 2, SPACE, 1, B, 0])),
            (true, glyphs(A, &[1, B, 2, B, 1, SPACE, 0])),
            (true, glyphs(SPACE, &[0, 1, 1, B, 0])),
            (false, by_class(A, 2, &[1, 3, 2, 3, 1, 3, 0])),
            (true, by_class(A, 2, &[1, 2, 2, 3, 1, 3, 0])),
            (true, by_class(A, 2, &[1, 3, 2, 2, 1, 3, 0])),
            (true, by_class(A, 2, &[1, 3, 2, 3, 1, 2, 0])),
            (true, by_class(A, 0, &[1, 3, 2, 3, 1, 0, 0])),
            (true, by_class(SPACE, 2, &[0, 1, 1, 3, 0])),
            (false, covered([A, B, A])),
            (true, covered([SPACE, B, A])),
            (true, covered([A, SPACE, A])),
            (true, covered([A, B, SPACE])),
        ] {
            assert_eq!(substitutions(&[(6, &context)]), reads, "{context:?}");
            assert_eq!(positioning(8, &context), reads, "{context:?}");
        }
        let reverse = |before, input, after| {
            let [before, input, after] = [before, input, after].map(|glyph| [1, 1, glyph]);
            let header = [1, 16, 1, 22, 1, 28, 1, C];
            substitutions(&[(8, &[&header, &input[..], &before, &after].concat())])
        };
        assert!(!reverse(A, B, A));
        assert!(reverse(SPACE, B, A));
        assert!(reverse(A, SPACE, A));
        assert!(reverse(A, B, SPACE));
    }

    #[test]
    fn test_spaces_must_only_be_kerned() {
        assert!(!positioning(1, &[1, 8, 4, 10, 1, 1, SPACE]));
        assert!(!positioning(1, &[1, 8, 1, 10, 1, 1, A]));
        assert!(positioning(1, &[1, 8, 1, 10, 1, 1, SPACE]));

        assert!(!positioning(2, &[1, 12, 4, 0, 1, 18, 1, 1, A, 1, SPACE, 5]));
        assert!(positioning(2, &[1, 12, 1, 0, 1, 18, 1, 1, SPACE, 1, A, 5]));
        assert!(!positioning(2, &[1, 12, 4, 4, 1, 18, 1, 1, A, 1, B, 5, 5]));
        assert!(positioning(
            2,
            &[1, 12, 4, 4, 1, 18, 1, 1, A, 1, SPACE, 5, 5]
        ));

        let by_class = |first, second| [2, 16, first, second, 0, 0, 0, 0, 1, 1, SPACE];
        assert!(!positioning(2, &by_class(4, 0)));
        assert!(positioning(2, &by_class(1, 0)));
        assert!(positioning(2, &by_class(4, 4)));

        assert!(!positioning(3, &[1, 10, 1, 0, 0, 1, 1, A]));
        assert!(positioning(3, &[1, 10, 1, 0, 0, 1, 1, SPACE]));
    }

    fn glyph_metamorphosis(kind: u16, subtable: &[u16]) -> bool {
        let long = |len: usize| [(len >> 16) as u16, len as u16];
        let subtable_len = long(12 + 2 * subtable.len());
        let chain_len = long(28 + 2 * subtable.len());
        let chain = [&[0, 1], &chain_len[..], &[0, 0, 0, 1], &subtable_len].concat();
        let chain = [&chain[..], &[0, kind, 0, 1]].concat();
        crosses(b"morx", &[&[2, 0, 0, 1], &chain[..], subtable].concat())
    }

    fn states(offsets: &[u16], entries: &[u16], data: &[u16]) -> Vec<u16> {
        let start = 16 + 4 * offsets.len() as u16;
        let entries_at = start + 54;
        let data_at = entries_at + 2 * entries.len() as u16;
        let mut table = vec![0, 7, 0, start, 0, start + 12, 0, entries_at];
        table.extend(offsets.iter().flat_map(|offset| [0, data_at + offset]));
        table.extend([8, 1, 3, 4, 5, 6]);
        table.extend([0, 0, 0, 0, 1, 0, 3]);
        table.extend([0, 0, 0, 0, 1, 0, 3]);
        table.extend([0, 0, 0, 0, 1, 2, 4]);
        [&table, entries, data].concat()
    }

    const NONE: u16 = NO_LOOKUP;

    #[test]
    fn test_state_machines_must_restart_at_a_space() {
        let machine = |at_space: [u16; 4], at_b: [u16; 4], b_after_a: [u16; 4]| {
            let nothing = [0, 0, NONE, NONE];
            let entries = [nothing, [2, PUSH, NONE, NONE], at_space, at_b, b_after_a].concat();
            glyph_metamorphosis(1, &states(&[0], &entries, &[0, 4, 8, 1, 1, C]))
        };
        let nothing = [0, 0, NONE, NONE];
        let marked = [0, 0, 0, NONE];
        assert!(!machine(nothing, nothing, nothing));
        assert!(!machine(nothing, nothing, marked));
        assert!(machine(nothing, marked, nothing));
        assert!(machine(nothing, [0, PUSH, 0, NONE], nothing));
        assert!(machine(nothing, [2, 0, NONE, 0], marked));
        assert!(!machine([0, DONT_ADVANCE, NONE, NONE], nothing, nothing));
        assert!(machine([2, 0, NONE, NONE], nothing, nothing));
        assert!(machine([2, DONT_ADVANCE, NONE, NONE], nothing, nothing));
        assert!(machine([0, PUSH, NONE, NONE], nothing, nothing));
        assert!(machine(marked, nothing, nothing));
        assert!(machine([0, 0, NONE, 0], nothing, nothing));
        assert!(machine([0, DONT_ADVANCE, NONE, 0], nothing, nothing));
    }

    #[test]
    fn test_huge_state_machines_are_refused() {
        let machine = |class_count: u16| {
            let mut table = vec![0, class_count, 0, 20, 0, 48, 0, 32, 0, 32];
            table.extend([8, 1, 3, 4, 5, 6, 0, 0, NONE, NONE, 2, 0, NONE, NONE]);
            let states = table.len();
            table.resize(states + 3 * usize::from(class_count), 0);
            table[states + 4] = 1;
            glyph_metamorphosis(1, &table)
        };
        assert!(!machine(1000));
        assert!(machine(40000));
    }

    #[test]
    fn test_ligatures_must_not_use_glyphs_before_a_space() {
        let machine = |at_a: u16, at_b: [u16; 3], b_after_a: [u16; 3]| {
            let entries = [[0, 0, 0], [2, at_a, 0], [0, 0, 0], at_b, b_after_a].concat();
            let actions = [0, 0, 0, 0, 0x8000, 0];
            glyph_metamorphosis(2, &states(&[0, 12, 12], &entries, &actions))
        };
        let ligate = |action| [0, PUSH | LIGATE, action];
        assert!(!machine(PUSH, [0, 0, 0], ligate(1)));
        assert!(!machine(PUSH, ligate(2), ligate(1)));
        assert!(machine(PUSH, [0, 0, 0], ligate(0)));
        assert!(machine(PUSH, ligate(1), ligate(1)));
        assert!(machine(0, [0, 0, 0], ligate(1)));
        assert!(machine(PUSH | DONT_ADVANCE, [0, 0, 0], ligate(1)));
    }

    #[test]
    fn test_other_glyph_metamorphosis() {
        assert!(!glyph_metamorphosis(4, &[8, A, 1, C]));
        assert!(glyph_metamorphosis(4, &[8, SPACE, 1, C]));
        let entries = [[0, 0, NONE, NONE]; 5].concat();
        assert!(glyph_metamorphosis(0, &states(&[], &entries, &[])));
        assert!(glyph_metamorphosis(5, &states(&[0], &entries, &[0])));
    }

    #[test]
    fn test_kerning_must_be_between_pairs() {
        let kern = |coverage| crosses(b"kern", &[0, 1, 0, 14, coverage, 0, 0, 0, 0]);
        assert!(!kern(0x0001));
        assert!(kern(0x0005));
        let states = [4, 10, 16, 24, 28, 0, 2, 0x0101, 0, 0, 0, 0, 16, 0];
        assert!(crosses(
            b"kern",
            &[&[1, 0, 0, 1, 0, 36, 1, 0], &states[..]].concat()
        ));
        let kerx = |coverage: [u16; 2], data: &[u16]| {
            let len = 12 + 2 * data.len() as u16;
            let header = [2, 0, 0, 1, 0, len, coverage[0], coverage[1], 0, 0];
            crosses(b"kerx", &[&header, data].concat())
        };
        assert!(!kerx([0, 0], &[0; 8]));
        assert!(kerx([0x4000, 0], &[0; 8]));
        assert!(kerx(
            [0, 1],
            &[
                0, 4, 0, 20, 0, 26, 0, 42, 0, 46, 8, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0
            ]
        ));
        assert!(crosses(b"mort", &[]));
    }

    #[test]
    fn test_unreadable_tables_count_as_crossing() {
        let data = CFData::from_buffer(&[0]);
        let table = |tag: &[u8; 4]| (tag == b"GSUB").then(|| data.clone());
        assert!(rules_may_cross_spaces(table, SPACE, [].into_iter()));
        assert!(!rules_may_cross_spaces(|_| None, SPACE, [].into_iter()));
    }
}
