import * as React from "react";
import { Music, UploadCloud } from "lucide-react";
import { cn } from "@/lib/utils";

interface AudioDropzoneProps {
  onFileSelected: (file: File) => void;
  disabled?: boolean;
  selectedFile?: File | null;
}

const ACCEPTED_AUDIO = ".mp3,.wav,.flac,.m4a,audio/mpeg,audio/wav,audio/flac,audio/mp4,audio/x-m4a";

export function AudioDropzone({
  onFileSelected,
  disabled = false,
  selectedFile,
}: AudioDropzoneProps) {
  const inputRef = React.useRef<HTMLInputElement>(null);
  const [dragging, setDragging] = React.useState(false);

  const handleFileList = (files: FileList | null) => {
    if (!files || files.length === 0) return;
    onFileSelected(files[0]);
    if (inputRef.current) inputRef.current.value = "";
  };

  return (
    <div
      onDragOver={(e) => {
        e.preventDefault();
        if (!disabled) setDragging(true);
      }}
      onDragLeave={(e) => {
        e.preventDefault();
        setDragging(false);
      }}
      onDrop={(e) => {
        e.preventDefault();
        setDragging(false);
        if (disabled) return;
        handleFileList(e.dataTransfer.files);
      }}
      onClick={() => !disabled && inputRef.current?.click()}
      role="button"
      tabIndex={0}
      onKeyDown={(e) => {
        if ((e.key === "Enter" || e.key === " ") && !disabled) {
          e.preventDefault();
          inputRef.current?.click();
        }
      }}
      className={cn(
        "group relative flex cursor-pointer flex-col items-center justify-center rounded-2xl border-2 border-dashed px-6 py-10 text-center transition-all duration-200",
        dragging
          ? "scale-[1.01] border-[#FACC15] bg-[#FACC15]/15 shadow-xl shadow-[#FACC15]/15"
          : "border-[#FACC15]/45 bg-card/90 hover:border-[#FACC15] hover:bg-card hover:shadow-lg hover:shadow-[#FACC15]/10",
        disabled && "pointer-events-none opacity-60"
      )}
    >
      <input
        ref={inputRef}
        type="file"
        accept={ACCEPTED_AUDIO}
        disabled={disabled}
        onChange={(e) => handleFileList(e.target.files)}
        className="hidden"
      />

      <div
        className={cn(
          "flex h-14 w-14 items-center justify-center rounded-2xl border transition-all duration-200",
          dragging
            ? "border-[#FACC15] bg-[#FACC15] text-[#0A0A0A]"
            : "border-[#FACC15]/30 bg-[#FACC15] text-[#0A0A0A] shadow-md shadow-[#FACC15]/25 group-hover:scale-105"
        )}
      >
        {dragging || selectedFile ? (
          <Music className="h-7 w-7" />
        ) : (
          <UploadCloud className="h-7 w-7" />
        )}
      </div>

      <span className="mt-3 rounded-full bg-secondary px-2.5 py-0.5 text-[11px] font-bold uppercase tracking-wider text-muted-foreground">
        MP3 • WAV • FLAC • M4A
      </span>

      <h2 className="mt-2.5 text-base font-bold text-foreground sm:text-lg">
        {dragging
          ? "¡Soltá tu canción ahora!"
          : selectedFile
            ? selectedFile.name
            : "Arrastrá tu canción acá o hacé clic para elegir"}
      </h2>

      <p className="mt-1 max-w-md text-xs text-muted-foreground">
        {selectedFile
          ? "Hacé clic o arrastrá otro archivo si querés cambiar de canción"
          : "Procesamiento 100% local en tu equipo • Sin límites de nube"}
      </p>

      <div className="mt-4 inline-flex items-center gap-2 rounded-xl bg-[#FACC15] px-4 py-2 text-xs font-bold text-[#0A0A0A] shadow-sm transition-colors group-hover:bg-[#EAB308] sm:text-sm">
        {selectedFile ? "Cambiar canción" : "Elegir archivo de audio"}
      </div>
    </div>
  );
}
