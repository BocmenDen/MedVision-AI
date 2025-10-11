using Avalonia.Platform.Storage;
using MedVisionAI.Models;
using Newtonsoft.Json;
using Newtonsoft.Json.Linq;
using System;
using System.Collections.Generic;
using System.Net.Http;
using System.Threading.Tasks;


namespace MedVisionAI.Utils
{
    public static class SeriesUploadServer
    {
        public static async Task<Dictionary<string, AIResult>> UploadServer(IStorageFile storageItem, string url)
        {
            using var sr = await storageItem.OpenReadAsync();
            using var client = new HttpClient();
            using var form = new MultipartFormDataContent
            {
                { new StreamContent(sr), "file", storageItem.Name }
            };
            var response = await client.PostAsync(url, form);

            if (!response.IsSuccessStatusCode)
                throw new Exception(response.ReasonPhrase);

            var json = await response.Content.ReadAsStringAsync();

            var serverResults = JsonConvert.DeserializeObject<JToken>(json)!;

            if(serverResults.Type == JTokenType.String)
                throw new Exception(serverResults.ToString());
            
            return serverResults.ToObject<Dictionary<string, AIResult>>()!;
        }
    }
}
