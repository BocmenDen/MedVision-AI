using Avalonia.Platform.Storage;
using FellowOakDicom;
using FellowOakDicom.Imaging;
using SkiaSharp;
using System;
using System.Collections.Generic;
using System.IO;
using System.IO.Compression;
using System.Threading.Tasks;

namespace MedVisionAI.Utils
{
    public record class SeriesFolder(string Path, string Name);

    public class SeriesLoader(string pathFolder)
    {
        public async Task<List<SeriesFolder>> LoadSeries(IStorageFile zipPath)
        {
            string tempDir = Path.Combine(Path.GetTempPath(), Guid.NewGuid().ToString());
            Directory.CreateDirectory(tempDir);
            using var sr = await zipPath.OpenReadAsync();
            ZipFile.ExtractToDirectory(sr, tempDir);
            List<SeriesFolder> result = [];
            foreach (var dir in Directory.GetDirectories(tempDir, "*", SearchOption.AllDirectories))
            {
                var dicomFiles = Directory.GetFiles(dir, "*.dcm");
                if (dicomFiles.Length == 0) continue;
                string seriesName = Path.GetRelativePath(tempDir, dir).Replace('\\', '/');

                string patchSave = Path.Combine(pathFolder, Guid.NewGuid().ToString());
                Directory.CreateDirectory(patchSave);
                int indexNameFile = 0;
                foreach (var dicomPath in dicomFiles)
                    ConvertDicomToPng(dicomPath, patchSave, ref indexNameFile);
                result.Add(new SeriesFolder(patchSave, seriesName));
            }
            Directory.Delete(tempDir, recursive: true);
            return result;
        }

        private static void ConvertDicomToPng(string dicomPath, string outputDirectory, ref int indexNameFile)
        {
            var dicomFile = DicomFile.Open(dicomPath);
            if (!dicomFile.Dataset.Contains(DicomTag.PixelData)) return;
            var dicomImage = new DicomImage(dicomFile.Dataset);
            for (int i = 0; i < dicomImage.NumberOfFrames; i++)
            {
                string fileName = Path.Combine(outputDirectory, $"{indexNameFile:D12}.png");
                using var skBitmap = dicomImage.RenderImage(i).AsSKBitmap();
                using var skImage = SKImage.FromBitmap(skBitmap);
                using var data = skImage.Encode(SKEncodedImageFormat.Png, 100);
                using var stream = File.OpenWrite(fileName);
                data.SaveTo(stream);
                indexNameFile++;
            }
        }
    }
}
