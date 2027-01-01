namespace NeuralNetworkLab.Drawing;

/// <summary>Where to write the words on a map so that none covers another, however close together their dots are.</summary>
public sealed class WordLabels(double width, double height)
{
    private const double LineHeight = 15;

    // where each was last time: a word stays put while there's room, rather than jumping about as the dots move
    private readonly Dictionary<string, (double X, double Y)> _last = [];

    /// <param name="X">The left of the word.</param>
    /// <param name="Y">The middle of it.</param>
    public sealed record Label(string Word, double X, double Y, double Width, double DotX, double DotY)
    {
        /// <summary>The nearest place on it to its dot.</summary>
        public (double X, double Y) End => (Math.Clamp(DotX, X, X + Width), Math.Clamp(DotY, Y - LineHeight / 2 + 2, Y + LineHeight / 2 - 2));

        public bool IsFar => Math.Abs(End.X - DotX) + Math.Abs(End.Y - DotY) > 12;
    }

    public IReadOnlyList<Label> Arrange(IReadOnlyList<(string Word, double X, double Y)> dots)
    {
        var placed = new List<Label>();
        foreach (var (word, x, y) in dots)
        {
            var wide = 7.4 * word.Length + 9;
            Label At((double X, double Y) from) => new(word, x + from.X, y + from.Y, wide, x, y);
            bool Fits(Label l) => l.X >= 2 && l.X + wide <= width - 2 && l.Y >= 9 && l.Y <= height - 9
                && placed.All(p => l.X >= p.X + p.Width || p.X >= l.X + wide || Math.Abs(l.Y - p.Y) >= LineHeight)
                && dots.All(d => d.X + 5 < l.X || d.X - 5 > l.X + wide || Math.Abs(d.Y - l.Y) > LineHeight / 2 + 2);

            var places = Places(wide);
            if (_last.TryGetValue(word, out var last) && Math.Abs(last.X) + Math.Abs(last.Y) < 160)
            {
                places = places.TakeWhile(p => Far(p, wide) < 0.5 * Far(last, wide)).Append(last).Concat(places);
            }

            var label = places.Select(At).FirstOrDefault(Fits) ?? At((7, 0));
            _last[word] = (label.X - x, label.Y - y);
            placed.Add(label);
        }

        return placed;
    }

    /// <summary>Beside the dot, then in wider and wider rings round it.</summary>
    private static IEnumerable<(double X, double Y)> Places(double wide)
    {
        yield return (7, 0);
        yield return (-7 - wide, 0);
        for (var ring = 14; ring < 300; ring += 8)
        {
            for (var i = 0; i < 24; i++)
            {
                var (up, across) = Math.SinCos(Math.Tau * i / 24);
                yield return (across * (ring + wide / 2) - wide / 2, up * ring);
            }
        }
    }

    private static double Far((double X, double Y) from, double wide) => Math.Max(Math.Abs(from.X + wide / 2) - wide / 2, Math.Abs(from.Y));
}
