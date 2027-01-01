using System.Collections.Concurrent;
using NeuralNetworkLab.Optimisers;
using NeuralNetworkLab.Training;

namespace NeuralNetworkLab.Language;

/// <param name="MadeUp">What the sentences use the made-up word as.</param>
/// <param name="Seed">Where the words start, and which sentences it sees.</param>
public sealed record WordSpec(WordKind MadeUp = WordKind.Animal, int Seed = 1);

/// <param name="Steps">Batches learnt from.</param>
/// <param name="Loss">Smoothed.</param>
public sealed record WordSnapshot(WordNetwork Network, long Steps, double Loss, IReadOnlyList<LossPoint> History);

/// <summary>Learns numbers for words by hiding one word of a sentence at a time and guessing it from the others.</summary>
public sealed class WordTrainingSession : BackgroundTrainer
{
    /// <summary>Gaps filled before each change to the weights.</summary>
    public const int BatchSize = 16;

    /// <summary>Batches in a unit of work: one is over far too quickly to keep time with.</summary>
    public const int BatchesAtATime = 5;

    private const float LearningRate = 0.003f;
    private const int FullSpeed = 1000;
    private const int MaxHistory = 1000;

    private static readonly Dictionary<string, int> Places = WordSentences.Words.Select((word, i) => (word, i)).ToDictionary(w => w.word, w => w.i);
    private static readonly ConcurrentDictionary<WordKind, double> Commonness = new();

    private readonly WordSpec _spec;
    private readonly WordNetwork _network;
    private readonly Optimiser _optimiser = new Adam();
    private readonly Random _random;
    private readonly List<LossPoint> _history = [];
    private int _historyEvery = 10;
    private long _steps;
    private double _loss;
    private volatile WordSnapshot _current;

    /// <param name="from">What to carry on from.</param>
    /// <exception cref="InvalidDataException"><paramref name="from"/> is from another network, or damaged.</exception>
    public WordTrainingSession(WordSpec spec, SavedRun? from = null)
    {
        _spec = spec;
        _random = new Random(spec.Seed);
        _network = WordNetwork.Create(WordSentences.Words.Count, spec.Seed);
        if (from is not null)
        {
            from.CopyTo(_network.Parameters);
            _optimiser = from.RestoreOptimiser(_network.Parameters);
            (_steps, _historyEvery) = (from.Steps, from.HistoryEvery);
            _history.AddRange(from.History);
            _loss = _history.Count > 0 ? _history[^1].Train : 0;
            _random = new Random(unchecked(spec.Seed + (int)_steps));
        }

        _current = Snapshot();
    }

    public WordSnapshot Current => _current;

    /// <summary>A word's row in the table.</summary>
    public static int Place(string word) => Places[word];

    /// <summary>Whether a word is ever hidden. "The" is in every sentence, so it would take up half of the learning.</summary>
    public static bool CanHide(string word) => word != "the";

    /// <summary>The words around one in a sentence, as the network is given them.</summary>
    public static int[] Around(IReadOnlyList<string> sentence, int hidden) =>
        [.. Enumerable.Range(hidden - WordNetwork.Reach, 2 * WordNetwork.Reach + 1).Where(i => i != hidden).Select(i => Places[i >= 0 && i < sentence.Count ? sentence[i] : WordSentences.Nothing])];

    /// <summary>The loss for not looking at the sentence, and only knowing how common each word is.</summary>
    public static double CommonnessLoss(WordKind madeUp) => Commonness.GetOrAdd(madeUp, use =>
    {
        const int count = 20000;
        var random = new Random(1);
        var shares = Enumerable.Range(0, count).Select(_ => Hide(random, use)).GroupBy(h => h.Sentence[h.Hidden]).Select(g => (double)g.Count() / count);
        return -shares.Sum(s => s * Math.Log(s));
    });

    /// <summary>How many of the words in groups have one of their own group closest to them, out of <see cref="Grouped"/>.</summary>
    public static int WithTheirOwn(WordNetwork network, WordKind madeUp) =>
        Grouped.Count(w => WordSentences.Kind(Closest(network, w).First(), madeUp) == WordSentences.Kind(w, madeUp));

    /// <summary>The words that belong to a group.</summary>
    public static IReadOnlyList<string> Grouped { get; } = [.. WordSentences.Words.Where(WordSentences.HasGroup)];

    /// <summary>The other words that belong to a group, the closest first.</summary>
    public static IEnumerable<string> Closest(WordNetwork network, string word) =>
        Grouped.Where(w => w != word).OrderBy(w => network.Distance(Places[word], Places[w]));

    /// <summary>What it has learnt, to carry on from another time, or null if there's nothing worth keeping.</summary>
    public SavedRun? Save()
    {
        SavedRun? saved = null;
        WithState(() => saved = _steps == 0 ? null : SavedRun.Of(_network.Parameters, OptimiserKind.Adam, _optimiser, _steps, (int)_steps, _history, _historyEvery));
        return saved;
    }

    /// <summary>Some batches, then stop.</summary>
    public void Step(int batches = 1)
    {
        Pause();
        WithState(() =>
        {
            for (var i = 0; i < batches; i++)
            {
                Learn();
            }
        });
    }

    protected override bool Advance()
    {
        for (var i = 0; i < BatchesAtATime; i++)
        {
            Learn();
        }

        return true;
    }

    protected override void Publish() => _current = Snapshot();

    private static (string[] Sentence, int Hidden) Hide(Random random, WordKind madeUp)
    {
        var sentence = WordSentences.Write(random, madeUp);
        int hidden;
        do
        {
            hidden = random.Next(sentence.Length);
        }
        while (!CanHide(sentence[hidden]));

        return (sentence, hidden);
    }

    private void Learn()
    {
        _network.ClearGradients();
        double loss = 0;
        for (var i = 0; i < BatchSize; i++)
        {
            var (sentence, hidden) = Hide(_random, _spec.MadeUp);
            var around = Around(sentence, hidden);
            _network.Guess(around);
            loss += _network.Learn(around, Places[sentence[hidden]]) / BatchSize;
        }

        foreach (var parameter in _network.Parameters)
        {
            for (var i = 0; i < parameter.Count; i++)
            {
                parameter.Gradients[i] /= BatchSize;
            }
        }

        // smaller and smaller steps, so the words settle down instead of jostling for ever
        _optimiser.Update(_network.Parameters, LearningRate / (1 + Math.Max(0, _steps - FullSpeed) / (float)FullSpeed));
        _steps++;
        _loss = _steps == 1 ? loss : 0.98 * _loss + 0.02 * loss;
        if (_steps % _historyEvery == 0)
        {
            _history.Add(new LossPoint((int)_steps, _loss, null));
            if (_history.Count > MaxHistory)
            {
                _historyEvery *= 2;
                _history.RemoveAll(p => p.Epoch % _historyEvery != 0);
            }
        }
    }

    private WordSnapshot Snapshot() => new(_network.Clone(), _steps, _loss, _history.ToArray());
}
