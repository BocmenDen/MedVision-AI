using System;
using System.Collections.Generic;
using System.IO;

namespace MedVisionAI
{
    public class Consts
    {
        public readonly static Dictionary<string, string> Servers = new()
        {
            { "Без CUDA", "http://77.221.145.108/upload" },
            { "С CUDA", "https://med-vision-ai.ru.tuna.am/upload" }
        };

        public readonly static string PathStorageFolder = GetAppDataFolder();

        private static string GetAppDataFolder()
        {
            string folder;
            folder = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.Personal), "MedVisionAI");
            Directory.CreateDirectory(folder);
            return folder;
        }
    }
}
