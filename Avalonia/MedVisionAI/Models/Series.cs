using System;
using System.Collections.Generic;

namespace MedVisionAI.Models
{
    public class Series
    {
        public required string Name { get; set; }
        public required string Path { get; set; }
        public required IReadOnlyList<string> Images { get; set; }
        public required AIResult AIResult { get; init; }
        public DateTime Created { get; init; } = DateTime.Now;
        public int State => AIResult.IsNotError ? (AIResult.FirstModelAI!.ClassIndex == 0 ? 0 : 2) : 1;

        public string GetPatchImage(string basePatch, string patchImage) => System.IO.Path.Combine(System.IO.Path.Combine(System.IO.Path.GetFullPath(basePatch), Path), patchImage);
        public string GetPatchFolder(string basePatch) => System.IO.Path.Combine(System.IO.Path.GetFullPath(basePatch), Path);
    }
}
