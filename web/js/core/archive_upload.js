export function isZipFile(fileOrName) {
    if (!fileOrName) return false;
    const name = typeof fileOrName === "string"
        ? fileOrName
        : String(fileOrName.name || "");
    return /\.zip$/i.test(name.trim());
}

export function uploadArchiveFile(file, onProgress) {
    return new Promise((resolve, reject) => {
        const form = new FormData();
        form.append("files", file, file?.name || "archive.zip");

        const xhr = new XMLHttpRequest();
        xhr.open("POST", "/1hew/upload_archive", true);
        xhr.upload.onprogress = (event) => {
            if (!event.lengthComputable) {
                onProgress?.(null);
                return;
            }
            const percent = Math.max(
                0,
                Math.min(100, Math.round((event.loaded / event.total) * 100)),
            );
            onProgress?.(percent);
        };
        xhr.onload = () => {
            let data = null;
            try {
                data = JSON.parse(xhr.responseText || "{}");
            } catch {}
            if (xhr.status !== 200) {
                reject(new Error(data?.error || `upload failed: ${xhr.status}`));
                return;
            }
            if (!data?.path) {
                reject(new Error(data?.error || "upload failed"));
                return;
            }
            resolve(data);
        };
        xhr.onerror = () => reject(new Error("upload failed"));
        xhr.onabort = () => reject(new Error("upload aborted"));
        xhr.send(form);
    });
}
