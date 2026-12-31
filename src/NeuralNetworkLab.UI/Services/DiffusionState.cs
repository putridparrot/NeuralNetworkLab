using NeuralNetworkLab.Diffusion;
using NeuralNetworkLab.Training;

namespace NeuralNetworkLab.Services;

/// <summary>What the Digits page is working on when it draws them from noise.</summary>
public sealed class DiffusionState : TrainedPage
{
    private sealed record Saved(DiffusionSpec Spec, SavedRun Run);

    /// <param name="store">Where to keep what it learns.</param>
    public DiffusionState(TrainingStore store) : base(store, "digits-noise")
    {
        var saved = Store.Open<Saved>(Name);
        Session = Carry(saved?.Spec is null ? null : saved.Run, run => new DiffusionTrainingSession(saved!.Spec, run), Create);
        Spec = Opened is null ? Spec : saved!.Spec;
        IsKept();
    }

    public DiffusionSpec Spec { get; private set; } = new();
    public DiffusionTrainingSession Session { get; private set; }
    public bool IsRunning => Session.IsRunning;

    /// <summary>The digit it's drawing.</summary>
    public int Digit { get; set; } = 3;

    /// <summary>Which noise it starts from.</summary>
    public int Noise { get; set; } = 1;

    /// <summary>How many goes it has at a drawing.</summary>
    public int Goes { get; set; } = Denoiser.Levels;

    public void Change(DiffusionSpec spec)
    {
        var restart = spec.Neurons != Spec.Neurons || spec.Seed != Spec.Seed;
        Spec = spec;
        if (restart)
        {
            Reset();
        }
        else
        {
            Session.Update(spec);
        }
    }

    public void Reset() => StartAgain(() =>
    {
        Session.Dispose();
        Session = Create();
    });

    protected override object? Progress => (Session.Current.Steps, Spec);

    protected override bool Save() => Session.Save() is { } run && Store.Save(Name, new Saved(Spec, run));

    public override void Dispose() => Session.Dispose();

    private DiffusionTrainingSession Create() => new(Spec);
}
