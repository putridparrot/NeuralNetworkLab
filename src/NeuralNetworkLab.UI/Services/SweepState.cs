using NeuralNetworkLab.Datasets;
using NeuralNetworkLab.Training;

namespace NeuralNetworkLab.Services;

/// <summary>What the Sweep page is set to try, and the last sweep.</summary>
public sealed class SweepState(LabState lab, DigitsState digits) : IDisposable
{
    /// <summary>The curves chart has this many lines to give out.</summary>
    public const int MostValues = 5;

    private IReadOnlyList<string> _chosen = [];
    private SweepKind _kind = SweepKind.LearningRate;
    private bool _onDigits;

    /// <summary>Whether to start from the Digits page's network rather than the Lab's.</summary>
    public bool OnDigits
    {
        get => _onDigits;
        set
        {
            _onDigits = value;
            _chosen = [];
            Epochs = value ? 20 : 100; // an epoch of the digits is 20 times the work
        }
    }

    public SweepKind Kind
    {
        // the experiment may have changed since it was chosen
        get => Kinds.Contains(_kind) ? _kind : SweepKind.LearningRate;
        set
        {
            _kind = value;
            _chosen = [];
        }
    }

    public int Seeds { get; set; } = 5;
    public int Epochs { get; set; } = 100;
    public bool ByLoss { get; set; }
    public Sweep? Current { get; private set; }

    public ExperimentSpec Spec => OnDigits ? digits.Spec : lab.Spec;
    public IReadOnlyList<SweepKind> Kinds => SweepSettings.Kinds(Spec, OnDigits);
    public IReadOnlyList<SweepValue> Options => SweepSettings.Values(Kind, Spec, OnDigits);

    /// <summary>The values to try: the ones picked, or to begin with a few around the experiment's own.</summary>
    public IReadOnlyList<SweepValue> Chosen
    {
        get
        {
            var options = Options;
            var picked = options.Where(o => _chosen.Contains(o.Name)).ToArray();
            if (picked.Length > 0)
            {
                return picked;
            }

            var spec = Spec.ToJson();
            var own = options.ToList().FindIndex(o => o.Spec.ToJson() == spec);
            return options.Skip(Math.Clamp(own - 1, 0, Math.Max(0, options.Count - 4))).Take(4).ToArray();
        }
    }

    public bool CanStart => Chosen.Count >= 2 && Current is not { IsRunning: true };

    /// <summary>Adds or takes away a value to try.</summary>
    public void Toggle(SweepValue value)
    {
        var names = Chosen.Select(c => c.Name).ToList();
        if (!names.Remove(value.Name) && names.Count < MostValues)
        {
            names.Add(value.Name);
        }

        if (names.Count > 0)
        {
            _chosen = names;
        }
    }

    public async Task StartAsync()
    {
        var (kind, values, seeds, epochs, onDigits) = (Kind, Chosen, Seeds, Epochs, OnDigits);
        var sweep = await Task.Run(() => new Sweep(kind, values, seeds, epochs, onDigits ? DigitsDataset.Load() : null));
        Current?.Dispose();
        Current = sweep;
        _ = sweep.Start();
    }

    /// <summary>Sets up the page a sweep started from with one of its values. Gives back that page's address.</summary>
    public string Use(Sweep sweep, int value)
    {
        var spec = sweep.Values[value].Spec;
        if (sweep.Data is not null)
        {
            digits.Change(spec);
            return "/digits";
        }

        lab.Change(spec);
        return "/";
    }

    public void Dispose() => Current?.Dispose();
}
