using NeuralNetworkLab.Memories;

namespace NeuralNetworkLab.Services;

/// <summary>What the Remember shapes page is working on.</summary>
public sealed class RecallState
{
    public const int MostOwn = 6;
    private const int Tries = 40;

    private readonly Random _random = new();
    private readonly bool[] _squares = [.. Shape.Get("X").Squares];
    private readonly int[] _order = Enumerable.Range(0, Shape.Count).ToArray();
    private int _next;
    private int _owned;

    public RecallState()
    {
        Remembered = [Shape.Get("X"), Shape.Get("T"), Shape.Get("L")];
        Learn();
        Begin();
    }

    public IReadOnlyList<Shape> Remembered { get; private set; }

    /// <summary>Everything that can be remembered: the ones it comes with, then the user's own.</summary>
    public IEnumerable<Shape> Shapes => [.. Shape.All, .. Remembered.Where(s => s.IsOwn)];

    public HopfieldNetwork Network { get; private set; } = null!;
    public IReadOnlyList<bool> Squares => _squares;

    /// <summary>The energy at the start and after each neuron's turn.</summary>
    public List<double> Energies { get; } = [];

    public int Turns => Energies.Count - 1;

    /// <summary>The neuron that had the last turn.</summary>
    public int? Latest { get; private set; }

    public bool IsRunning { get; private set; }
    public bool IsSettled { get; private set; }

    /// <summary>How many squares Damage changes.</summary>
    public int Damage { get; private set; } = 10;

    /// <summary>How often it gets back to a remembered shape after that much damage, or null if it remembers none.</summary>
    public double? Repaired { get; private set; }

    /// <summary>Goes up with every change, for the page to follow.</summary>
    public int Version { get; private set; }

    /// <summary>The remembered shape that's on the grid, if one is, and whether it's inside out.</summary>
    public (Shape Shape, bool Opposite)? Match
    {
        get
        {
            foreach (var shape in Remembered)
            {
                var same = Same(shape);
                if (same is 0 or Shape.Count)
                {
                    return (shape, same == 0);
                }
            }

            return null;
        }
    }

    /// <summary>Whether a shape stays put when the network is given it.</summary>
    public bool Holds(Shape shape) => Network.IsSettled(shape.Squares);

    /// <summary>Remembers a shape, or forgets it if it's remembered.</summary>
    public void Toggle(Shape shape)
    {
        Remembered = Remembered.Contains(shape) ? [.. Remembered.Where(s => s != shape)] : [.. Remembered, shape];
        Learn();
        Begin();
    }

    /// <summary>Why the grid can't be remembered as a shape of the user's own, or null if it can.</summary>
    public string? WhyNotRemember =>
        _squares.Distinct().Count() == 1 ? "Draw something first."
        : Match is { Opposite: false } m ? $"It already remembers this, as {m.Shape.Name}."
        : Remembered.Count(s => s.IsOwn) >= MostOwn ? $"It has {MostOwn} of your own, which is as many as fit here. Forget one first."
        : null;

    public void RememberGrid()
    {
        if (WhyNotRemember is null)
        {
            Toggle(Shape.All.FirstOrDefault(s => Same(s) == Shape.Count) ?? new Shape($"Yours {++_owned}", _squares.ToArray(), IsOwn: true));
        }
    }

    public void Show(Shape shape) => Change(i => shape.Squares[i]);

    public void Clear() => Change(_ => false);

    public void TurnInsideOut() => Change(i => !_squares[i]);

    public void Set(int square, bool on)
    {
        if (_squares[square] != on)
        {
            Change(i => i == square ? on : _squares[i]);
        }
    }

    public void SetDamage(int squares)
    {
        Damage = squares;
        Test();
        Version++;
    }

    /// <summary>Changes some squares, picked at random.</summary>
    public void DoDamage()
    {
        var hit = Picked(_random, Damage);
        Change(i => hit.Contains(i) != _squares[i]);
    }

    public void Start()
    {
        IsRunning = !IsSettled;
        Version++;
    }

    public void Pause()
    {
        IsRunning = false;
        Version++;
    }

    /// <summary>Gives some neurons a turn each, stopping when none would change.</summary>
    public void Step(int turns = 1)
    {
        for (var i = 0; i < turns && !IsSettled; i++)
        {
            if (_next == 0)
            {
                _random.Shuffle(_order);
            }

            Latest = _order[_next];
            _next = (_next + 1) % _order.Length;
            Network.Update(_squares, Latest.Value);
            Energies.Add(Network.Energy(_squares));
            IsSettled = Network.IsSettled(_squares);
        }

        IsRunning &= !IsSettled;
        Version++;
    }

    private void Change(Func<int, bool> square)
    {
        var squares = Enumerable.Range(0, Shape.Count).Select(square).ToArray();
        squares.CopyTo(_squares, 0);
        Begin();
    }

    private void Begin()
    {
        (_next, Latest, IsRunning) = (0, null, false);
        Energies.Clear();
        Energies.Add(Network.Energy(_squares));
        IsSettled = Network.IsSettled(_squares);
        Version++;
    }

    private void Learn()
    {
        Network = new HopfieldNetwork(Shape.Count, Remembered.Select(s => s.Squares));
        Test();
    }

    private void Test()
    {
        var random = new Random(1); // the same damage each time, so the score only changes when something else does
        var right = 0;
        foreach (var shape in Remembered)
        {
            for (var i = 0; i < Tries; i++)
            {
                var hit = Picked(random, Damage);
                var squares = shape.Squares.Select((on, s) => hit.Contains(s) != on).ToArray();
                Network.Settle(squares, random);
                right += squares.SequenceEqual(shape.Squares) ? 1 : 0;
            }
        }

        Repaired = Remembered.Count == 0 ? null : (double)right / (Remembered.Count * Tries);
    }

    private int Same(Shape shape) => shape.Squares.Zip(_squares).Count(s => s.First == s.Second);

    private static HashSet<int> Picked(Random random, int count)
    {
        var all = Enumerable.Range(0, Shape.Count).ToArray();
        random.Shuffle(all);
        return [.. all.Take(count)];
    }
}
