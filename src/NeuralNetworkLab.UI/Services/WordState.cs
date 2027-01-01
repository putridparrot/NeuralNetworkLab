using NeuralNetworkLab.Language;
using NeuralNetworkLab.Training;

namespace NeuralNetworkLab.Services;

/// <summary>What the Words page is working on.</summary>
public sealed class WordState : TrainedPage
{
    private sealed record Saved(WordSpec Spec, SavedRun Run);

    private double _speed = 30;

    /// <param name="store">Where to keep what it learns.</param>
    public WordState(TrainingStore store) : base(store, "words")
    {
        var saved = Store.Open<Saved>(Name);
        Session = Carry(saved?.Spec is null ? null : saved.Run, run => new WordTrainingSession(saved!.Spec, run), Create);
        Spec = Opened is null ? Spec : saved!.Spec;
        Session.UnitsPerSecond = _speed;
        IsKept();
    }

    public WordSpec Spec { get; private set; } = new();
    public WordTrainingSession Session { get; private set; }
    public bool IsRunning => Session.IsRunning;

    /// <summary>The word picked out on the map.</summary>
    public string Word { get; set; } = WordSentences.MadeUp;

    /// <summary>How fast to train, in rounds of <see cref="WordTrainingSession.BatchesAtATime"/> batches a second, or 0 for as fast as it can.</summary>
    public double Speed
    {
        get => _speed;
        set => Session.UnitsPerSecond = _speed = value;
    }

    /// <summary>Starts again with other settings.</summary>
    public void Change(WordSpec spec)
    {
        Spec = spec;
        Reset();
    }

    public void Reset() => StartAgain(() =>
    {
        Session.Dispose();
        Session = Create();
        Session.UnitsPerSecond = _speed;
    });

    protected override object? Progress => (Session.Current.Steps, Spec);

    protected override bool Save() => Session.Save() is { } run && Store.Save(Name, new Saved(Spec, run));

    public override void Dispose() => Session.Dispose();

    private WordTrainingSession Create() => new(Spec);
}
