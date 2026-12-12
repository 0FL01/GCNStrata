"""Original, independently authored synthetic programming tasks. No output labels."""
import json
import os
import random
import sys

from swift17_fit import ROOT, r

TASKS = {
    'pottery': [
        'A clay disc shrinks by a percentage on each firing. Compute initial diameter needed for a requested final diameter after a list of firings.',
        'Given ceramic tiles with width, height and count, group by shape allowing rotation and sum the counts.',
        'Plan a stack of nested bowls from diameter-depth pairs, requiring strict increase on both axes. Return a maximum length stack.',
        'Compute discarded clay after cutting the largest possible circular plate from a rectangle; return area and fraction discarded.'],
    'linguistics': [
        'Build a concordance mapping each casefolded word to its distinct one-based sentence numbers in appearance order. Input is a list of token lists.',
        'Find the shortest unique prefix for each distinct word, or None if that word is also a prefix of another word.',
        'Infer a consistent vowel substitution from two words or reject if consonants changed or the vowel substitution is not one-to-one.',
        'Count adjacent word pairs across a list of sentences without crossing sentence boundaries. Show the top k with lexical tie breaking.'],
    'origami': [
        'Fold a set of marked integer plane points left at x=k; discard crease points, merge duplicates and keep negative coordinates.',
        'Produce a mountain/valley crease sequence after n repeated paper folds, starting with M and using reverse-and-flip symmetry.',
        'Given a polyline of integer points, reflect it across y=x and reverse point order if necessary to retain winding.',
        'Validate a sequence of valley folds of a paper strip represented by a stack of labelled faces; folding the left half onto the right reverses stack order and flips faces.'],
    'aquarium': [
        'Given tank volume and a fraction replaced with pure water on each change, find the least changes needed to reach a target concentration.',
        'Distribute a fixed integer number of food pellets across tanks proportional to fish counts using largest remainders and stable ties.',
        'Return compatible fish for a tank given an inclusive pH range and temperature range for each fish. Require the entire tank range to be safe.',
        'From an unordered list of fish transfers (origin, destination, count), compute net tank changes and verify conservation.'],
    'auction': [
        'Implement a single-item sealed second-price auction with reserve and stable tie-breaking, returning winner and price or None.',
        'Find the minimum allowed bid strictly above a given price using a sorted table of thresholds and increments.',
        'Given lots and bids, list lots with no bids and lots with exactly one distinct bidder, preserving lot order.',
        'Reconstruct a descending price auction from an initial price, integer decrement and a sequence of yes/no answers. Stop at first yes or zero.'],
    'geology': [
        'Aggregate consecutive strata of identical rock into one layer and preserve total thickness, ignoring zero-thickness entries.',
        'Find the material at each requested depth in a borehole log. The deeper layer owns the boundary. Reject depths outside the log.',
        'Given labelled samples with mass and volume, return bulk density by material, not the mean of individual densities.',
        'Determine the shortest contiguous core containing all required mineral names in any order, with earliest tie break.']}


def main():
    os.umask(0o077)
    assert __debug__ and r.sha(ROOT/'frozen/pin.json') == '1b7a084f7a712551ae4e2c3a628350b0b672c5132144ae31e8f3c67982915e21'
    st = ROOT.parents[1]/'strata'
    sys.path[:0] = [str(st/'serve'), str(st/'tools')]
    from frontend import ChatTemplate
    from strata_tokenizer import Tokenizer
    cfg = ROOT.parent/'pp-screen-r1/swift12.json'
    assert r.sha(cfg) == 'f6832c5e7d92b07b1ad0ecb29b986b70db33738240c3f329e3d57f8fc7c901e2'
    path = r.Path(json.loads(cfg.read_text())['tokenizer'])
    tok = Tokenizer.from_dir(path)
    template = ChatTemplate(path/'chat_template.jinja')
    rows = []
    for family, tasks in TASKS.items():
        for j, task in enumerate(tasks):
            system = 'You maintain a small educational Python library. Write clear executable Python 3 without dependencies.'
            suffix = ['Give a solution and three short assert tests.', 'Use a pure function. Explain one pitfall and include two checks.',
                      'State the invariant, give code and discuss complexity.', 'Provide a typed function, a docstring and an edge-case test.'][j]
            messages = [dict(role='system', content=system), dict(role='user', content=task+' '+suffix)]
            prompt = template.render(messages, tools=None, enable_thinking=False)
            ids = tok.encode(prompt, parse_special=True)
            assert tok.decode(ids) == prompt and task in prompt and prompt.endswith('<|im_start|>assistant\n<think></think>')
            rows.append(dict(case=f'{family}-{j}', family=family, ids=ids, cap=384, input_sha256=r.ids_sha(ids),
                             request_sha256=r.hashlib.sha256(json.dumps(messages).encode()).hexdigest()))
    random.Random(1701).shuffle(rows)
    assert len(rows) == len({x['input_sha256'] for x in rows}) == 24
    r.disjoint(r.inputs('train'), rows)
    dest = ROOT/'fresh.private.jsonl'
    with dest.open('x') as out:
        for row in rows:
            print(json.dumps(row, sort_keys=True), file=out)
    print(len(rows), sum(len(x['ids']) for x in rows), r.sha(dest))


if __name__ == '__main__':
    main()
