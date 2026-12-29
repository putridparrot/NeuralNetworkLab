using System.Buffers.Binary;

namespace NeuralNetworkLab.Drawing;

/// <summary>Makes small pictures as data: URIs an img or SVG image can show, without any JavaScript.</summary>
public static class Bitmap
{
    private const int HeaderSize = 54;

    /// <summary>A full-colour picture. <paramref name="pixels"/> are 0xRRGGBB, from the top left.</summary>
    public static string FromPixels(int width, int height, ReadOnlySpan<int> pixels)
    {
        var stride = (width * 3 + 3) / 4 * 4; // rows are padded to a multiple of 4 bytes
        var file = new byte[HeaderSize + stride * height];
        WriteHeader(file, width, height, bitsPerPixel: 24, colours: 0);
        for (var y = 0; y < height; y++)
        {
            var at = HeaderSize + (height - 1 - y) * stride; // BMP rows run from the bottom up
            for (var x = 0; x < width; x++)
            {
                var pixel = pixels[y * width + x];
                file[at++] = (byte)pixel;
                file[at++] = (byte)(pixel >> 8);
                file[at++] = (byte)(pixel >> 16);
            }
        }

        return ToUri(file);
    }

    /// <summary>A picture in at most 16 colours, a sixth of the size: there can be a hundred on screen, many times a second.</summary>
    /// <param name="levels">Which colour each pixel is, from the top left.</param>
    /// <param name="colours">Up to 16 colours, as 0xRRGGBB.</param>
    public static string FromLevels(int width, int height, ReadOnlySpan<byte> levels, ReadOnlySpan<int> colours)
    {
        var start = HeaderSize + colours.Length * 4;
        var stride = (width + 1) / 2;
        stride = (stride + 3) / 4 * 4;
        var file = new byte[start + stride * height];
        WriteHeader(file, width, height, bitsPerPixel: 4, colours.Length);
        for (var i = 0; i < colours.Length; i++)
        {
            BinaryPrimitives.WriteInt32LittleEndian(file.AsSpan(HeaderSize + i * 4), colours[i]);
        }

        for (var y = 0; y < height; y++)
        {
            var row = file.AsSpan(start + (height - 1 - y) * stride, stride);
            for (var x = 0; x < width; x++)
            {
                row[x / 2] |= (byte)(x % 2 == 0 ? levels[y * width + x] << 4 : levels[y * width + x]);
            }
        }

        return ToUri(file);
    }

    private static void WriteHeader(Span<byte> file, int width, int height, short bitsPerPixel, int colours)
    {
        file[0] = (byte)'B';
        file[1] = (byte)'M';
        BinaryPrimitives.WriteInt32LittleEndian(file[2..], file.Length);
        BinaryPrimitives.WriteInt32LittleEndian(file[10..], HeaderSize + colours * 4);
        BinaryPrimitives.WriteInt32LittleEndian(file[14..], 40);
        BinaryPrimitives.WriteInt32LittleEndian(file[18..], width);
        BinaryPrimitives.WriteInt32LittleEndian(file[22..], height);
        BinaryPrimitives.WriteInt16LittleEndian(file[26..], 1);
        BinaryPrimitives.WriteInt16LittleEndian(file[28..], bitsPerPixel);
        BinaryPrimitives.WriteInt32LittleEndian(file[46..], colours);
    }

    private static string ToUri(byte[] file) => "data:image/bmp;base64," + Convert.ToBase64String(file);
}
