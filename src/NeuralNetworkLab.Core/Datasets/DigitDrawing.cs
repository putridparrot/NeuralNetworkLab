namespace NeuralNetworkLab.Datasets;

/// <summary>
/// Turns a drawing into the same kind of 8x8 image as the digits dataset: scaled to fill its height, no wider than its digits are, drawn on a 32x32
/// grid, then the filled cells counted in each 4x4 block.
/// </summary>
public static class DigitDrawing
{
    private const int Grid = 32;
    private const int Block = Grid / DigitsDataset.Side;
    private const float PenRadius = 2.1f;

    // The dataset's digits, whichever they are, are about this wide, and its outer columns are nearly always empty. Wider
    // drawings have to be squeezed to match: the network has never seen any, and takes a round 6 for a 4.
    private const float Widest = 20;

    // Nearly every digit in the dataset has at least this much ink, even a 1. A plain line has half as much, so it's gone
    // over with a thicker pen, up to a limit that stops a dot becoming a blob.
    private const float LeastInk = 15;
    private const float ThickestPen = 4.5f;

    public static float[] ToImage(IReadOnlyList<IReadOnlyList<(float X, float Y)>> strokes)
    {
        var pen = PenRadius;
        var image = Draw(strokes, pen);
        while (image.Sum() is > 0 and < LeastInk && pen < ThickestPen)
        {
            pen += 0.4f;
            image = Draw(strokes, pen);
        }

        return image;
    }

    private static float[] Draw(IReadOnlyList<IReadOnlyList<(float X, float Y)>> strokes, float pen)
    {
        var image = new float[DigitsDataset.Pixels];
        var points = strokes.SelectMany(s => s).ToArray();
        if (points.Length == 0)
        {
            return image;
        }

        float left = points.Min(p => p.X), right = points.Max(p => p.X), top = points.Min(p => p.Y), bottom = points.Max(p => p.Y);
        var room = Grid - 2 * pen;
        // the same scale both ways where it fits, so a 1 stays thin
        var scale = room / MathF.Max(MathF.Max(right - left, bottom - top), 1e-3f);
        var scaleX = MathF.Min(scale, (Widest - 2 * pen) / MathF.Max(right - left, 1e-3f));
        float offsetX = Grid / 2f - scaleX * (left + right) / 2, offsetY = Grid / 2f - scale * (top + bottom) / 2;

        var filled = new bool[Grid * Grid];
        foreach (var stroke in strokes.Where(s => s.Count > 0))
        {
            var placed = stroke.Select(p => (X: p.X * scaleX + offsetX, Y: p.Y * scale + offsetY)).ToArray();
            for (var i = 0; i < placed.Length; i++)
            {
                Fill(filled, placed[Math.Max(0, i - 1)], placed[i], pen);
            }
        }

        for (var y = 0; y < Grid; y++)
        {
            for (var x = 0; x < Grid; x++)
            {
                if (filled[y * Grid + x])
                {
                    image[y / Block * DigitsDataset.Side + x / Block] += 1f / (Block * Block);
                }
            }
        }

        return image;
    }

    private static void Fill(bool[] filled, (float X, float Y) a, (float X, float Y) b, float pen)
    {
        for (var y = 0; y < Grid; y++)
        {
            for (var x = 0; x < Grid; x++)
            {
                if (Distance(x + 0.5f, y + 0.5f, a, b) <= pen)
                {
                    filled[y * Grid + x] = true;
                }
            }
        }
    }

    private static float Distance(float x, float y, (float X, float Y) a, (float X, float Y) b)
    {
        float dx = b.X - a.X, dy = b.Y - a.Y;
        var length = dx * dx + dy * dy;
        var t = length == 0 ? 0 : Math.Clamp(((x - a.X) * dx + (y - a.Y) * dy) / length, 0, 1);
        return MathF.Sqrt(MathF.Pow(x - a.X - t * dx, 2) + MathF.Pow(y - a.Y - t * dy, 2));
    }
}
