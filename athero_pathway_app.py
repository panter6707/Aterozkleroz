"""Tkinter + NumPy ile genişletilebilir ateroskleroz olasılığı simülatörü.

Bu uygulama eğitim ve prototipleme amaçlıdır; klinik tanı, tedavi veya risk
skorlaması için kullanılmamalıdır. Varsayılan katsayılar literatürden türetilmiş
klinik doğrulanmış değerler değil, biyolojik yönü örnekleyen sezgisel ağırlıklardır.
"""

from __future__ import annotations

import json
import tkinter as tk
from dataclasses import asdict, dataclass
from pathlib import Path
from tkinter import messagebox, ttk
from typing import Iterable

import numpy as np

CUSTOM_PATHWAYS_FILE = Path(__file__).with_name("custom_pathways.json")


@dataclass
class Pathway:
    """Bir hücre sinyal yolağının risk modelindeki tanımı."""

    name: str
    weight: float
    default_amount: float = 0.0
    unit: str = "% aktivasyon"
    scale_max: float = 100.0
    description: str = ""
    custom: bool = False

    @property
    def direction(self) -> str:
        if self.weight > 0:
            return "Artırır"
        if self.weight < 0:
            return "Azaltır"
        return "Nötr"


DEFAULT_PATHWAYS: tuple[Pathway, ...] = (
    Pathway("NF-κB inflamasyon", 1.15, description="Sitokin ve inflamatuvar yanıt aktivasyonu"),
    Pathway("NLRP3 inflammazom", 1.05, description="IL-1β/IL-18 ekseni ve inflammazom aktivitesi"),
    Pathway("JAK/STAT", 0.75, description="İnflamatuvar transkripsiyon sinyali"),
    Pathway("TLR4/MyD88", 0.85, description="Doğuştan bağışıklık ve endotoksin/oxLDL sinyali"),
    Pathway("MAPK/ERK", 0.55, description="Düz kas proliferasyonu ve stres yanıtı"),
    Pathway("PI3K/Akt/endotel koruma", -0.65, description="Endotel sağkalımı ve NO üretimi ile ilişkili koruyucu eksen"),
    Pathway("AMPK", -0.90, description="Metabolik denge, anti-inflamatuvar ve anti-oksidan yanıt"),
    Pathway("Nrf2 antioksidan", -0.95, description="Antioksidan gen yanıtı"),
    Pathway("eNOS/NO", -1.10, description="Nitrik oksit aracılı vazoprotektif sinyal"),
    Pathway("TGF-β/fibrozis", 0.35, description="Matriks/fibrotik yeniden şekillenme"),
    Pathway("PPARγ", -0.55, description="Lipid metabolizması ve anti-inflamatuvar düzenleme"),
    Pathway("LOX-1/oxLDL alımı", 1.20, description="Okside LDL alımı ve köpük hücre oluşumu"),
)


class AtherosclerosisRiskApp(tk.Tk):
    """Sinyal yolağı ve damar ölçülerinden lojistik risk skoru hesaplayan arayüz."""

    def __init__(self) -> None:
        super().__init__()
        self.title("Ateroskleroz Yolak + Damar Olasılığı - NumPy")
        self.geometry("1120x780")
        self.minsize(960, 680)

        self.pathways: list[Pathway] = list(DEFAULT_PATHWAYS) + self.load_custom_pathways()
        self.amount_vars: dict[str, tk.StringVar] = {}
        self.diameter_var = tk.StringVar(value="4.0")
        self.wall_thickness_var = tk.StringVar(value="0.6")
        self.flow_velocity_var = tk.StringVar(value="30.0")
        self.intima_thickness_var = tk.StringVar(value="0.10")
        self.media_thickness_var = tk.StringVar(value="0.35")
        self.adventitia_thickness_var = tk.StringVar(value="0.15")
        self.intima_damage_var = tk.StringVar(value="0")
        self.media_damage_var = tk.StringVar(value="0")
        self.adventitia_damage_var = tk.StringVar(value="0")
        self.interlayer_blood_depth_var = tk.StringVar(value="0")
        self.interlayer_blood_length_var = tk.StringVar(value="0")
        self.result_var = tk.StringVar(value="Olasılık: -")
        self.score_var = tk.StringVar(value="Ham skor: -")
        self.vessel_var = tk.StringVar(value="Damar görseli için çap, kalınlık ve akış hızı girin.")
        self.flow_var = tk.StringVar(value="Akış görseli için başlangıç kan akış hızını girin.")
        self.layer_var = tk.StringVar(value="Tabaka hasarı ve tabaka arası kan için değerleri girin.")
        self.detail_var = tk.StringVar(value="Katkılar hesaplanmadı.")

        self._build_ui()
        self._render_pathway_rows()
        self._draw_empty_visuals()

    def _build_ui(self) -> None:
        header = ttk.Frame(self, padding=12)
        header.pack(fill="x")

        ttk.Label(
            header,
            text="Hücre Yolakları, Damar Çapı ve Kalınlığı ile Ateroskleroz Olasılığı",
            font=("TkDefaultFont", 16, "bold"),
        ).pack(anchor="w")
        ttk.Label(
            header,
            text=(
                "Yolakları 0-100 aktivasyon yüzdesi, molekül/kopya sayısı veya kendi belirlediğiniz birimle girin. "
                "Pozitif ağırlık riski artırır, negatif ağırlık azaltır. Model klinik amaçlı değildir."
            ),
            wraplength=1050,
        ).pack(anchor="w", pady=(6, 0))

        main = ttk.PanedWindow(self, orient="horizontal")
        main.pack(fill="both", expand=True, padx=12, pady=8)

        left = ttk.Frame(main)
        right = ttk.Frame(main)
        main.add(left, weight=3)
        main.add(right, weight=2)

        self.canvas = tk.Canvas(left, highlightthickness=0)
        scrollbar = ttk.Scrollbar(left, orient="vertical", command=self.canvas.yview)
        self.rows_frame = ttk.Frame(self.canvas)
        self.rows_frame.bind(
            "<Configure>", lambda _event: self.canvas.configure(scrollregion=self.canvas.bbox("all"))
        )
        self.canvas.create_window((0, 0), window=self.rows_frame, anchor="nw")
        self.canvas.configure(yscrollcommand=scrollbar.set)
        self.canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

        right_canvas = tk.Canvas(right, highlightthickness=0)
        right_scrollbar = ttk.Scrollbar(right, orient="vertical", command=right_canvas.yview)
        right_content = ttk.Frame(right_canvas, padding=10)
        right_content.bind(
            "<Configure>", lambda _event: right_canvas.configure(scrollregion=right_canvas.bbox("all"))
        )
        right_canvas.create_window((0, 0), window=right_content, anchor="nw")
        right_canvas.configure(yscrollcommand=right_scrollbar.set)
        right_canvas.pack(side="left", fill="both", expand=True)
        right_scrollbar.pack(side="right", fill="y")

        self._build_result_section(right_content)
        self._build_vessel_section(right_content)
        self._build_layer_section(right_content)
        self._build_flow_section(right_content)
        self._build_custom_pathway_section(right_content)

    def _build_result_section(self, parent: ttk.Frame) -> None:
        ttk.Label(parent, text="Sonuç ve Görsel Risk", font=("TkDefaultFont", 14, "bold")).pack(anchor="w")
        ttk.Label(parent, textvariable=self.result_var, font=("TkDefaultFont", 18, "bold")).pack(anchor="w", pady=6)
        ttk.Label(parent, textvariable=self.score_var).pack(anchor="w")
        self.risk_canvas = tk.Canvas(parent, width=390, height=74, bg="white", highlightthickness=1, highlightbackground="#cccccc")
        self.risk_canvas.pack(fill="x", pady=(8, 10))
        ttk.Label(parent, textvariable=self.detail_var, wraplength=390, justify="left").pack(anchor="w", pady=4)
        ttk.Button(parent, text="Olasılığı Hesapla", command=self.calculate_probability).pack(fill="x", pady=8)
        ttk.Button(parent, text="Görselleri Dosyaya Kaydet", command=self.save_visuals).pack(fill="x")
        ttk.Button(parent, text="Miktarları ve Damarı Sıfırla", command=self.reset_amounts).pack(fill="x", pady=(6, 0))

    def _build_vessel_section(self, parent: ttk.Frame) -> None:
        ttk.Separator(parent).pack(fill="x", pady=14)
        ttk.Label(parent, text="Damar Ölçüleri", font=("TkDefaultFont", 12, "bold")).pack(anchor="w")
        self._labeled_entry(parent, "Damar dış çapı (mm)", self.diameter_var)
        self._labeled_entry(parent, "Damar duvar kalınlığı / plak kalınlığı (mm)", self.wall_thickness_var)
        ttk.Label(
            parent,
            text=(
                "Kalınlık arttıkça lümen daralması ve risk skoru yükselir. "
                "Kalınlık çapın yarısından küçük olmalıdır."
            ),
            wraplength=390,
            foreground="#555555",
        ).pack(anchor="w", pady=(6, 8))
        self.vessel_canvas = tk.Canvas(parent, width=390, height=250, bg="white", highlightthickness=1, highlightbackground="#cccccc")
        self.vessel_canvas.pack(fill="x", pady=(0, 8))
        ttk.Label(parent, textvariable=self.vessel_var, wraplength=390, justify="left").pack(anchor="w")

    def _build_layer_section(self, parent: ttk.Frame) -> None:
        ttk.Separator(parent).pack(fill="x", pady=14)
        ttk.Label(parent, text="Damar Tabakaları ve Tabaka Arası Kan", font=("TkDefaultFont", 12, "bold")).pack(anchor="w")
        self._labeled_entry(parent, "İntima kalınlığı (mm)", self.intima_thickness_var)
        self._labeled_entry(parent, "Media kalınlığı (mm)", self.media_thickness_var)
        self._labeled_entry(parent, "Adventisya kalınlığı (mm)", self.adventitia_thickness_var)
        self._labeled_entry(parent, "İntima hasarı (0-10)", self.intima_damage_var)
        self._labeled_entry(parent, "Media hasarı (0-10)", self.media_damage_var)
        self._labeled_entry(parent, "Adventisya hasarı (0-10)", self.adventitia_damage_var)
        self._labeled_entry(parent, "Tabakalar arası kan derinliği (mm)", self.interlayer_blood_depth_var)
        self._labeled_entry(parent, "Tabakalar arası kan uzunluğu (mm)", self.interlayer_blood_length_var)
        ttk.Label(
            parent,
            text=(
                "Hasar değerleri 0-10 aralığındadır. Tabaka arasına kan girmesi için derinlik ve uzunluğu mm "
                "olarak verin; uygulama ayrışma/hematom olasılığını sezgisel olarak hesaplar."
            ),
            wraplength=390,
            foreground="#555555",
        ).pack(anchor="w", pady=(6, 8))
        self.layer_canvas = tk.Canvas(parent, width=390, height=250, bg="white", highlightthickness=1, highlightbackground="#cccccc")
        self.layer_canvas.pack(fill="x", pady=(0, 8))
        ttk.Label(parent, textvariable=self.layer_var, wraplength=390, justify="left").pack(anchor="w")

    def _build_flow_section(self, parent: ttk.Frame) -> None:
        ttk.Separator(parent).pack(fill="x", pady=14)
        ttk.Label(parent, text="Kan Akış Hızı", font=("TkDefaultFont", 12, "bold")).pack(anchor="w")
        self._labeled_entry(parent, "Başlangıç kan akış hızı (cm/sn)", self.flow_velocity_var)
        ttk.Label(
            parent,
            text=(
                "Daralma arttıkça aynı debiyi korumak için lümen içindeki akış hızı artar. "
                "Görsel; normal akış, plak başlangıcı, akış yamulması ve türbülansı dört aşamada gösterir."
            ),
            wraplength=390,
            foreground="#555555",
        ).pack(anchor="w", pady=(6, 8))
        self.flow_canvas = tk.Canvas(parent, width=390, height=360, bg="white", highlightthickness=1, highlightbackground="#cccccc")
        self.flow_canvas.pack(fill="x", pady=(0, 8))
        ttk.Label(parent, textvariable=self.flow_var, wraplength=390, justify="left").pack(anchor="w")

    def _build_custom_pathway_section(self, parent: ttk.Frame) -> None:
        ttk.Separator(parent).pack(fill="x", pady=14)
        ttk.Label(parent, text="Yeni Yolak Ekle", font=("TkDefaultFont", 12, "bold")).pack(anchor="w")
        self.new_name = tk.StringVar()
        self.new_weight = tk.StringVar()
        self.new_default = tk.StringVar(value="0")
        self.new_unit = tk.StringVar(value="% aktivasyon")
        self.new_scale_max = tk.StringVar(value="100")
        self.new_description = tk.StringVar()
        self._labeled_entry(parent, "Yolak adı", self.new_name)
        self._labeled_entry(parent, "Etki/ağırlık (-3 ile +3 önerilir)", self.new_weight)
        self._labeled_entry(parent, "Varsayılan değer", self.new_default)
        self._labeled_entry(parent, "Birim (örn. % aktivasyon, pg/mL, kopya, adet)", self.new_unit)
        self._labeled_entry(parent, "Referans/maksimum değer (normalizasyon için)", self.new_scale_max)
        self._labeled_entry(parent, "Açıklama (isteğe bağlı)", self.new_description)
        ttk.Button(parent, text="Yolağı Ekle ve Kaydet", command=self.add_custom_pathway).pack(fill="x", pady=8)

        ttk.Label(
            parent,
            text=(
                "İpucu: Varsayılan yolaklar % aktivasyon olarak 0-100 girilir. Özel yolakta birimi "
                "ve referans değerini siz seçebilirsiniz; değer/referans oranı modelde kullanılır."
            ),
            wraplength=390,
            foreground="#555555",
        ).pack(anchor="w", pady=(8, 0))

    @staticmethod
    def _labeled_entry(parent: ttk.Frame, label: str, variable: tk.StringVar) -> None:
        ttk.Label(parent, text=label).pack(anchor="w", pady=(8, 0))
        ttk.Entry(parent, textvariable=variable).pack(fill="x")

    def _render_pathway_rows(self) -> None:
        for child in self.rows_frame.winfo_children():
            child.destroy()
        self.amount_vars.clear()

        headings = ("Yolak", "Yön", "Ağırlık", "Değer", "Birim", "Referans", "Açıklama")
        for column, heading in enumerate(headings):
            ttk.Label(self.rows_frame, text=heading, font=("TkDefaultFont", 10, "bold")).grid(
                row=0, column=column, sticky="w", padx=5, pady=5
            )

        for row_index, pathway in enumerate(self.pathways, start=1):
            amount_var = tk.StringVar(value=str(pathway.default_amount))
            self.amount_vars[pathway.name] = amount_var
            ttk.Label(self.rows_frame, text=pathway.name).grid(row=row_index, column=0, sticky="w", padx=5, pady=3)
            ttk.Label(self.rows_frame, text=pathway.direction).grid(row=row_index, column=1, sticky="w", padx=5, pady=3)
            ttk.Label(self.rows_frame, text=f"{pathway.weight:+.2f}").grid(row=row_index, column=2, sticky="w", padx=5, pady=3)
            ttk.Entry(self.rows_frame, textvariable=amount_var, width=12).grid(
                row=row_index, column=3, sticky="we", padx=5, pady=3
            )
            ttk.Label(self.rows_frame, text=pathway.unit).grid(row=row_index, column=4, sticky="w", padx=5, pady=3)
            ttk.Label(self.rows_frame, text=f"{pathway.scale_max:g}").grid(row=row_index, column=5, sticky="w", padx=5, pady=3)
            ttk.Label(self.rows_frame, text=pathway.description, wraplength=240).grid(
                row=row_index, column=6, sticky="w", padx=5, pady=3
            )

    def calculate_probability(self) -> None:
        try:
            amounts = np.array([self._parse_pathway_value(self.amount_vars[p.name].get(), p) for p in self.pathways], dtype=float)
            diameter = self._parse_positive_float(self.diameter_var.get(), "Damar çapı")
            wall_thickness = self._parse_nonnegative_float(self.wall_thickness_var.get(), "Damar duvar kalınlığı")
            flow_velocity = self._parse_positive_float(self.flow_velocity_var.get(), "Kan akış hızı")
            layer_inputs = self._parse_layer_inputs()
            vessel_metrics = self._calculate_vessel_metrics(diameter, wall_thickness)
            flow_metrics = self._calculate_flow_metrics(flow_velocity, vessel_metrics)
            layer_metrics = self._calculate_layer_metrics(diameter, wall_thickness, vessel_metrics, layer_inputs)
        except ValueError as exc:
            messagebox.showerror("Geçersiz değer", str(exc))
            return

        weights = np.array([p.weight for p in self.pathways], dtype=float)
        scale_maxes = np.array([p.scale_max for p in self.pathways], dtype=float)
        normalized_amounts = np.clip(amounts / scale_maxes, 0.0, 1.0)
        pathway_score = float(np.dot(normalized_amounts, weights))
        baseline_log_odds = -1.2
        raw_score = (
            baseline_log_odds
            + pathway_score
            + vessel_metrics["geometry_score"]
            + flow_metrics["flow_score"]
            + layer_metrics["layer_score"]
        )
        probability = float(1.0 / (1.0 + np.exp(-raw_score)))

        contributions = normalized_amounts * weights
        top_indices = np.argsort(np.abs(contributions))[::-1][:5]
        top_lines = [
            f"{self.pathways[i].name} ({amounts[i]:g} {self.pathways[i].unit}): {contributions[i]:+.3f}"
            for i in top_indices
            if contributions[i] != 0
        ]
        top_lines.append(f"Damar geometrisi: {vessel_metrics['geometry_score']:+.3f}")
        top_lines.append(f"Akış/hemodinami: {flow_metrics['flow_score']:+.3f}")
        top_lines.append(f"Tabaka hasarı/kan girişi: {layer_metrics['layer_score']:+.3f}")
        detail = "En güçlü katkılar:\n" + "\n".join(top_lines)

        self.result_var.set(f"Olasılık: %{probability * 100:.1f}")
        self.score_var.set(f"Ham skor/log-odds: {raw_score:+.3f}")
        self.detail_var.set(detail)
        self.vessel_var.set(
            f"Dış çap: {diameter:.2f} mm | Duvar/plak: {wall_thickness:.2f} mm\n"
            f"Tahmini lümen çapı: {vessel_metrics['lumen_diameter']:.2f} mm | "
            f"Alan daralması: %{vessel_metrics['area_narrowing_percent']:.1f}"
        )
        self.flow_var.set(
            f"Başlangıç hız: {flow_velocity:.1f} cm/sn | "
            f"Daralma sonrası tahmini hız: {flow_metrics['post_stenosis_velocity']:.1f} cm/sn\n"
            f"Hız artış oranı: {flow_metrics['velocity_ratio']:.2f}x | "
            f"Akış bozulma indeksi: %{flow_metrics['disturbance_percent']:.1f}"
        )
        self.layer_var.set(
            f"Toplam tabaka kalınlığı: {layer_metrics['total_layer_thickness']:.2f} mm | "
            f"Hasar indeksi: %{layer_metrics['damage_index'] * 100:.1f}\n"
            f"Tabaka arası kan hacimsel yayılım indeksi: %{layer_metrics['blood_entry_index'] * 100:.1f} | "
            f"Ayrışma/hematom olasılığı: %{layer_metrics['dissection_probability'] * 100:.1f}"
        )
        self._draw_risk_bar(probability)
        self._draw_vessel(diameter, wall_thickness, vessel_metrics)
        self._draw_layer(layer_inputs, layer_metrics)
        self._draw_flow(flow_velocity, flow_metrics, vessel_metrics)

    @staticmethod
    def _parse_pathway_value(raw_value: str, pathway: Pathway) -> float:
        value = AtherosclerosisRiskApp._parse_nonnegative_float(raw_value, pathway.name)
        if pathway.scale_max <= 0.0:
            raise ValueError(f"{pathway.name} için referans/maksimum değer 0'dan büyük olmalıdır.")
        if value > pathway.scale_max:
            raise ValueError(
                f"{pathway.name} değeri {pathway.scale_max:g} {pathway.unit} referansını aşamaz. "
                "Daha büyük değer kullanmak istiyorsanız özel yolakta referans/maksimum değeri artırın."
            )
        return value

    @staticmethod
    def _parse_positive_float(raw_value: str, label: str) -> float:
        value = AtherosclerosisRiskApp._parse_float(raw_value, label)
        if value <= 0.0:
            raise ValueError(f"{label} 0'dan büyük olmalıdır.")
        return value

    @staticmethod
    def _parse_nonnegative_float(raw_value: str, label: str) -> float:
        value = AtherosclerosisRiskApp._parse_float(raw_value, label)
        if value < 0.0:
            raise ValueError(f"{label} negatif olamaz.")
        return value

    @staticmethod
    def _parse_float(raw_value: str, label: str) -> float:
        try:
            return float(raw_value.replace(",", "."))
        except ValueError as exc:
            raise ValueError(f"{label} sayı olmalıdır; örn. 0, 2.5 veya 10.") from exc

    def _parse_layer_inputs(self) -> dict[str, float]:
        intima = self._parse_nonnegative_float(self.intima_thickness_var.get(), "İntima kalınlığı")
        media = self._parse_nonnegative_float(self.media_thickness_var.get(), "Media kalınlığı")
        adventitia = self._parse_nonnegative_float(self.adventitia_thickness_var.get(), "Adventisya kalınlığı")
        if intima + media + adventitia <= 0.0:
            raise ValueError("Tabaka kalınlıklarının toplamı 0'dan büyük olmalıdır.")

        return {
            "intima_thickness": intima,
            "media_thickness": media,
            "adventitia_thickness": adventitia,
            "intima_damage": self._parse_damage(self.intima_damage_var.get(), "İntima hasarı"),
            "media_damage": self._parse_damage(self.media_damage_var.get(), "Media hasarı"),
            "adventitia_damage": self._parse_damage(self.adventitia_damage_var.get(), "Adventisya hasarı"),
            "blood_depth": self._parse_nonnegative_float(self.interlayer_blood_depth_var.get(), "Tabakalar arası kan derinliği"),
            "blood_length": self._parse_nonnegative_float(self.interlayer_blood_length_var.get(), "Tabakalar arası kan uzunluğu"),
        }

    @staticmethod
    def _parse_damage(raw_value: str, label: str) -> float:
        value = AtherosclerosisRiskApp._parse_nonnegative_float(raw_value, label)
        if value > 10.0:
            raise ValueError(f"{label} 0 ile 10 arasında olmalıdır.")
        return value

    @staticmethod
    def _calculate_vessel_metrics(diameter: float, wall_thickness: float) -> dict[str, float]:
        radius = diameter / 2.0
        if wall_thickness >= radius:
            raise ValueError("Damar duvar/plak kalınlığı, çapın yarısından küçük olmalıdır.")

        lumen_diameter = diameter - (2.0 * wall_thickness)
        original_area = np.pi * (diameter / 2.0) ** 2
        lumen_area = np.pi * (lumen_diameter / 2.0) ** 2
        area_narrowing = 1.0 - (lumen_area / original_area)
        wall_ratio = wall_thickness / radius
        geometry_score = (2.2 * wall_ratio) + (1.4 * area_narrowing)
        return {
            "lumen_diameter": float(lumen_diameter),
            "lumen_area": float(lumen_area),
            "original_area": float(original_area),
            "area_narrowing": float(area_narrowing),
            "area_narrowing_percent": float(area_narrowing * 100.0),
            "wall_ratio": float(wall_ratio),
            "geometry_score": float(geometry_score),
        }

    @staticmethod
    def _calculate_flow_metrics(flow_velocity: float, vessel_metrics: dict[str, float]) -> dict[str, float]:
        velocity_ratio = vessel_metrics["original_area"] / vessel_metrics["lumen_area"]
        post_stenosis_velocity = flow_velocity * velocity_ratio
        disturbance = min(1.0, vessel_metrics["area_narrowing"] * 0.75 + max(0.0, velocity_ratio - 1.0) * 0.18)
        velocity_deviation = abs(flow_velocity - 30.0) / 70.0
        flow_score = (0.9 * disturbance) + (0.35 * min(1.0, velocity_deviation))
        return {
            "post_stenosis_velocity": float(post_stenosis_velocity),
            "velocity_ratio": float(velocity_ratio),
            "disturbance": float(disturbance),
            "disturbance_percent": float(disturbance * 100.0),
            "flow_score": float(flow_score),
        }

    @staticmethod
    def _calculate_layer_metrics(
        diameter: float,
        wall_thickness: float,
        vessel_metrics: dict[str, float],
        layer_inputs: dict[str, float],
    ) -> dict[str, float]:
        total_layer_thickness = (
            layer_inputs["intima_thickness"]
            + layer_inputs["media_thickness"]
            + layer_inputs["adventitia_thickness"]
        )
        damage_values = np.array(
            [
                layer_inputs["intima_damage"],
                layer_inputs["media_damage"],
                layer_inputs["adventitia_damage"],
            ],
            dtype=float,
        )
        damage_weights = np.array([0.45, 0.35, 0.20], dtype=float)
        damage_index = float(np.dot(damage_values / 10.0, damage_weights))

        depth_fraction = min(1.0, layer_inputs["blood_depth"] / max(total_layer_thickness, 0.001))
        length_reference = max(diameter * 10.0, 1.0)
        length_fraction = min(1.0, layer_inputs["blood_length"] / length_reference)
        blood_entry_index = min(1.0, (0.60 * depth_fraction) + (0.40 * length_fraction))
        wall_mismatch = abs(total_layer_thickness - wall_thickness) / max(wall_thickness, 0.001)

        dissection_log_odds = (
            -3.0
            + (3.0 * damage_index)
            + (4.2 * blood_entry_index)
            + (1.0 * vessel_metrics["area_narrowing"])
            + (0.5 * min(1.0, wall_mismatch))
        )
        dissection_probability = float(1.0 / (1.0 + np.exp(-dissection_log_odds)))
        layer_score = (1.25 * damage_index) + (1.75 * blood_entry_index) + (1.10 * dissection_probability)
        return {
            "total_layer_thickness": float(total_layer_thickness),
            "damage_index": float(damage_index),
            "blood_entry_index": float(blood_entry_index),
            "depth_fraction": float(depth_fraction),
            "length_fraction": float(length_fraction),
            "wall_mismatch": float(wall_mismatch),
            "dissection_probability": dissection_probability,
            "layer_score": float(layer_score),
        }

    def _draw_empty_visuals(self) -> None:
        self._draw_risk_bar(0.0)
        self.vessel_canvas.delete("all")
        self.vessel_canvas.create_text(195, 118, text="Damar görseli hesaplama sonrası burada görünür.", fill="#555555")
        self.layer_canvas.delete("all")
        self.layer_canvas.create_text(195, 118, text="Damar tabakaları ve kan girişi hesaplama sonrası burada görünür.", fill="#555555")
        self.flow_canvas.delete("all")
        self.flow_canvas.create_text(195, 178, text="Akış görseli hesaplama sonrası burada görünür.", fill="#555555")

    def _draw_risk_bar(self, probability: float) -> None:
        self.risk_canvas.delete("all")
        x0, y0, x1, y1 = 20, 28, 370, 52
        fill_width = x0 + (x1 - x0) * probability
        color = self._risk_color(probability)
        self.risk_canvas.create_rectangle(x0, y0, x1, y1, outline="#999999", fill="#eeeeee")
        self.risk_canvas.create_rectangle(x0, y0, fill_width, y1, outline="", fill=color)
        self.risk_canvas.create_text(x0, 15, anchor="w", text="Düşük")
        self.risk_canvas.create_text((x0 + x1) / 2, 15, text="Orta")
        self.risk_canvas.create_text(x1, 15, anchor="e", text="Yüksek")
        self.risk_canvas.create_text((x0 + x1) / 2, 63, text=f"Görsel olasılık: %{probability * 100:.1f}", fill=color)

    def _draw_vessel(self, diameter: float, wall_thickness: float, metrics: dict[str, float]) -> None:
        self.vessel_canvas.delete("all")
        center_x, center_y = 195, 118
        outer_radius = 86
        wall_pixels = max(2, outer_radius * metrics["wall_ratio"])
        lumen_radius = max(2, outer_radius - wall_pixels)
        plaque_extent = max(15.0, min(330.0, metrics["area_narrowing"] * 300.0))

        self.vessel_canvas.create_oval(
            center_x - outer_radius,
            center_y - outer_radius,
            center_x + outer_radius,
            center_y + outer_radius,
            fill="#d28b63",
            outline="#8a4c2a",
            width=2,
        )
        self.vessel_canvas.create_oval(
            center_x - lumen_radius,
            center_y - lumen_radius,
            center_x + lumen_radius,
            center_y + lumen_radius,
            fill="#a8d9ff",
            outline="#2d77a6",
            width=2,
        )
        self.vessel_canvas.create_arc(
            center_x - outer_radius + 8,
            center_y - outer_radius + 8,
            center_x + outer_radius - 8,
            center_y + outer_radius - 8,
            start=35,
            extent=plaque_extent,
            fill="#f1c232",
            outline="#a17c00",
        )
        self.vessel_canvas.create_text(center_x, center_y, text="Lümen", fill="#1f4e79", font=("TkDefaultFont", 10, "bold"))
        self.vessel_canvas.create_text(16, 16, anchor="w", text=f"Dış çap: {diameter:.2f} mm")
        self.vessel_canvas.create_text(16, 34, anchor="w", text=f"Duvar/plak: {wall_thickness:.2f} mm")
        self.vessel_canvas.create_text(16, 218, anchor="w", text="Turuncu: damar duvarı | Sarı: plak/kalınlaşma | Mavi: lümen")
        self.vessel_canvas.create_text(
            374,
            218,
            anchor="e",
            text=f"Alan daralması: %{metrics['area_narrowing_percent']:.1f}",
            fill=self._risk_color(metrics["area_narrowing"]),
        )

    def _draw_layer(self, layer_inputs: dict[str, float], layer_metrics: dict[str, float]) -> None:
        self.layer_canvas.delete("all")
        x0, x1 = 58, 332
        y0, y1 = 48, 188
        total = layer_metrics["total_layer_thickness"]
        layers = (
            ("İntima", layer_inputs["intima_thickness"], layer_inputs["intima_damage"], "#f6b26b"),
            ("Media", layer_inputs["media_thickness"], layer_inputs["media_damage"], "#cc4125"),
            ("Adventisya", layer_inputs["adventitia_thickness"], layer_inputs["adventitia_damage"], "#b6d7a8"),
        )
        current_y = y0
        for name, thickness, damage, color in layers:
            height = max(8.0, (thickness / total) * (y1 - y0))
            next_y = min(y1, current_y + height)
            damage_overlay = self._risk_color(damage / 10.0)
            self.layer_canvas.create_rectangle(x0, current_y, x1, next_y, fill=color, outline="#555555")
            if damage > 0:
                self.layer_canvas.create_rectangle(x0, current_y, x0 + ((x1 - x0) * damage / 10.0), next_y, fill=damage_overlay, stipple="gray25", outline="")
            self.layer_canvas.create_text(18, (current_y + next_y) / 2, anchor="w", text=f"{name}: {thickness:.2f} mm")
            self.layer_canvas.create_text(370, (current_y + next_y) / 2, anchor="e", text=f"Hasar {damage:.1f}/10")
            current_y = next_y

        if layer_inputs["blood_depth"] > 0 or layer_inputs["blood_length"] > 0:
            blood_width = max(18, (x1 - x0) * layer_metrics["length_fraction"])
            blood_height = max(8, (y1 - y0) * layer_metrics["depth_fraction"] * 0.45)
            bx0 = x0 + 78
            by0 = y0 + 24
            self.layer_canvas.create_rectangle(bx0, by0, min(x1, bx0 + blood_width), by0 + blood_height, fill="#8b0000", outline="#4d0000")
            self.layer_canvas.create_text(195, by0 + blood_height + 14, text="Tabakalar arası kan", fill="#8b0000")

        self.layer_canvas.create_text(16, 18, anchor="w", text="Damar tabakaları: hasar ve tabaka arası kan simülasyonu")
        self.layer_canvas.create_text(195, 218, text=f"Ayrışma/hematom olasılığı: %{layer_metrics['dissection_probability'] * 100:.1f}", fill=self._risk_color(layer_metrics["dissection_probability"]))
        self.layer_canvas.create_text(195, 238, text=f"Kan yayılım indeksi: %{layer_metrics['blood_entry_index'] * 100:.1f}")

    def _draw_flow(self, flow_velocity: float, flow_metrics: dict[str, float], vessel_metrics: dict[str, float]) -> None:
        self.flow_canvas.delete("all")
        narrowing = vessel_metrics["area_narrowing"]
        disturbance = flow_metrics["disturbance"]
        stage_specs = (
            ("1) Normal akış", 52, 0.00, 0.0),
            ("2) Plak başlangıcı", 128, min(0.35, narrowing * 0.55 + 0.12), disturbance * 0.25),
            ("3) Akış yamulması", 204, min(0.62, narrowing * 0.80 + 0.22), disturbance * 0.65),
            ("4) Türbülans / geri akım", 280, min(0.82, narrowing * 1.05 + 0.32), disturbance),
        )

        for label, center_y, plaque_level, local_disturbance in stage_specs:
            self._draw_flow_stage(label, center_y, plaque_level, local_disturbance, flow_metrics)

        self.flow_canvas.create_text(18, 336, anchor="w", text=f"Başlangıç: {flow_velocity:.1f} cm/sn")
        self.flow_canvas.create_text(374, 336, anchor="e", text=f"Daralma sonrası: {flow_metrics['post_stenosis_velocity']:.1f} cm/sn")
        self.flow_canvas.create_text(195, 352, text=f"Bozulma: %{flow_metrics['disturbance_percent']:.1f} | Hız artışı: {flow_metrics['velocity_ratio']:.2f}x", fill=self._risk_color(disturbance))

    def _draw_flow_stage(
        self,
        label: str,
        center_y: int,
        plaque_level: float,
        disturbance: float,
        flow_metrics: dict[str, float],
    ) -> None:
        x0, x1 = 22, 368
        tilt = 13
        half_height = 24
        lumen_half = max(7.0, half_height * (1.0 - plaque_level * 0.58))
        top_left = center_y - half_height + tilt
        top_right = center_y - half_height - tilt
        bottom_left = center_y + half_height + tilt
        bottom_right = center_y + half_height - tilt

        self.flow_canvas.create_polygon(
            x0, top_left, x1, top_right, x1, bottom_right, x0, bottom_left,
            fill="#9f1024", outline="#6d0715", width=2,
        )
        self.flow_canvas.create_polygon(
            x0 + 8, center_y - lumen_half + tilt * 0.72,
            x1 - 8, center_y - lumen_half - tilt * 0.72,
            x1 - 8, center_y + lumen_half - tilt * 0.72,
            x0 + 8, center_y + lumen_half + tilt * 0.72,
            fill="#c83a4a", outline="",
        )
        self._draw_blood_cells(center_y, plaque_level)

        if plaque_level > 0:
            plaque_width = 50 + 118 * plaque_level
            plaque_height = 8 + 27 * plaque_level
            plaque_x = 134
            self.flow_canvas.create_oval(
                plaque_x, center_y + lumen_half - plaque_height,
                plaque_x + plaque_width, center_y + lumen_half + plaque_height * 0.45,
                fill="#f1d36b", outline="#ad7f17", width=1,
            )
            if plaque_level > 0.45:
                self.flow_canvas.create_oval(
                    plaque_x + 72, center_y - lumen_half - plaque_height * 0.18,
                    plaque_x + plaque_width + 30, center_y - lumen_half + plaque_height,
                    fill="#f6e08e", outline="#ad7f17", width=1,
                )

        self.flow_canvas.create_text(18, center_y - 36, anchor="w", text=label, fill="#333333")
        self._draw_curved_flow_arrows(center_y, lumen_half, plaque_level, disturbance, flow_metrics)

    def _draw_blood_cells(self, center_y: int, plaque_level: float) -> None:
        cell_count = 8 if plaque_level < 0.4 else 5
        for index in range(cell_count):
            x = 56 + index * 36
            y = center_y + ((index % 3) - 1) * 9
            if plaque_level > 0.55 and 138 < x < 260:
                y -= 14
            self.flow_canvas.create_oval(x, y - 4, x + 12, y + 4, fill="#7b0c1b", outline="#b94a58")

    def _draw_curved_flow_arrows(
        self,
        center_y: int,
        lumen_half: float,
        plaque_level: float,
        disturbance: float,
        flow_metrics: dict[str, float],
    ) -> None:
        arrow_color = self._risk_color(max(disturbance, plaque_level * 0.55))
        width = 2 + int(min(2.5, flow_metrics["velocity_ratio"] - 1.0))
        if plaque_level < 0.18:
            self.flow_canvas.create_line(42, center_y - 30, 335, center_y - 55, arrow=tk.LAST, smooth=True, fill="#8b0018", width=3)
            self.flow_canvas.create_line(70, center_y, 322, center_y - 6, arrow=tk.LAST, smooth=True, fill="#1f1f1f", width=width)
            return

        self.flow_canvas.create_line(
            48, center_y, 128, center_y - 2, 176, center_y - lumen_half + 8, 252, center_y - lumen_half - 5, 340, center_y - 18,
            arrow=tk.LAST, smooth=True, fill=arrow_color, width=width,
        )
        self.flow_canvas.create_line(
            54, center_y + 12, 130, center_y + 10, 172, center_y + lumen_half - 4, 245, center_y + lumen_half + 4, 324, center_y + 2,
            arrow=tk.LAST, smooth=True, fill="#222222", width=width,
        )
        self.flow_canvas.create_line(36, center_y - 42, 136, center_y - 56, 246, center_y - 48, 352, center_y - 68, arrow=tk.LAST, smooth=True, fill="#8b0018", width=2)

        eddy_count = int(round(disturbance * 5))
        for index in range(eddy_count):
            x = 245 + index * 20
            y = center_y + 8 + (index % 2) * 10
            self.flow_canvas.create_arc(x, y - 14, x + 26, y + 12, start=30, extent=300, outline="#351010", width=2)
            self.flow_canvas.create_line(x + 14, y, x + 2, y + 8, arrow=tk.LAST, fill="#351010", width=1)

    @staticmethod
    def _risk_color(value: float) -> str:
        clipped = max(0.0, min(1.0, value))
        if clipped < 0.5:
            ratio = clipped / 0.5
            red = int(46 + (241 - 46) * ratio)
            green = int(160 + (196 - 160) * ratio)
            blue = int(67 + (15 - 67) * ratio)
        else:
            ratio = (clipped - 0.5) / 0.5
            red = int(241 + (204 - 241) * ratio)
            green = int(196 + (55 - 196) * ratio)
            blue = int(15 + (55 - 15) * ratio)
        return f"#{red:02x}{green:02x}{blue:02x}"

    def save_visuals(self) -> None:
        output_dir = Path(__file__).with_name("generated_visuals")
        output_dir.mkdir(exist_ok=True)
        canvases = {
            "risk_bar.ps": self.risk_canvas,
            "vessel_cross_section.ps": self.vessel_canvas,
            "vessel_layers.ps": self.layer_canvas,
            "blood_flow.ps": self.flow_canvas,
        }
        for filename, canvas in canvases.items():
            canvas.postscript(file=str(output_dir / filename), colormode="color")
        messagebox.showinfo("Görseller kaydedildi", f"Görseller şu klasöre kaydedildi:\n{output_dir}")

    def reset_amounts(self) -> None:
        for pathway in self.pathways:
            self.amount_vars[pathway.name].set(str(pathway.default_amount))
        self.diameter_var.set("4.0")
        self.wall_thickness_var.set("0.6")
        self.flow_velocity_var.set("30.0")
        self.intima_thickness_var.set("0.10")
        self.media_thickness_var.set("0.35")
        self.adventitia_thickness_var.set("0.15")
        self.intima_damage_var.set("0")
        self.media_damage_var.set("0")
        self.adventitia_damage_var.set("0")
        self.interlayer_blood_depth_var.set("0")
        self.interlayer_blood_length_var.set("0")
        self.result_var.set("Olasılık: -")
        self.score_var.set("Ham skor: -")
        self.vessel_var.set("Damar görseli için çap, kalınlık ve akış hızı girin.")
        self.flow_var.set("Akış görseli için başlangıç kan akış hızını girin.")
        self.layer_var.set("Tabaka hasarı ve tabaka arası kan için değerleri girin.")
        self.detail_var.set("Katkılar hesaplanmadı.")
        self._draw_empty_visuals()

    def add_custom_pathway(self) -> None:
        name = self.new_name.get().strip()
        description = self.new_description.get().strip()
        if not name:
            messagebox.showerror("Eksik bilgi", "Yolak adı boş olamaz.")
            return
        if any(pathway.name.casefold() == name.casefold() for pathway in self.pathways):
            messagebox.showerror("Tekrarlı yolak", "Bu isimde bir yolak zaten var.")
            return
        try:
            weight = float(self.new_weight.get().replace(",", "."))
            scale_max = self._parse_positive_float(self.new_scale_max.get(), "Referans/maksimum değer")
            unit = self.new_unit.get().strip() or "birim"
            default_amount = self._parse_nonnegative_float(self.new_default.get(), "Varsayılan değer")
            if default_amount > scale_max:
                raise ValueError("Varsayılan değer referans/maksimum değerden büyük olamaz.")
        except ValueError as exc:
            messagebox.showerror("Geçersiz değer", str(exc))
            return

        pathway = Pathway(
            name=name,
            weight=weight,
            default_amount=default_amount,
            unit=unit,
            scale_max=scale_max,
            description=description,
            custom=True,
        )
        self.pathways.append(pathway)
        self.save_custom_pathways(pathway)
        self._render_pathway_rows()
        self.new_name.set("")
        self.new_weight.set("")
        self.new_default.set("0")
        self.new_unit.set("% aktivasyon")
        self.new_scale_max.set("100")
        self.new_description.set("")
        messagebox.showinfo("Kaydedildi", f"{name} yolağı eklendi.")

    @staticmethod
    def load_custom_pathways() -> list[Pathway]:
        if not CUSTOM_PATHWAYS_FILE.exists():
            return []
        try:
            raw_pathways = json.loads(CUSTOM_PATHWAYS_FILE.read_text(encoding="utf-8"))
            pathways: list[Pathway] = []
            for item in raw_pathways:
                pathway_data = dict(item)
                pathway_data.setdefault("unit", "% aktivasyon")
                pathway_data.setdefault("scale_max", 100.0)
                pathway_data["custom"] = True
                pathways.append(Pathway(**pathway_data))
            return pathways
        except (OSError, TypeError, ValueError, json.JSONDecodeError) as exc:
            messagebox.showwarning("Özel yolaklar yüklenemedi", f"Dosya okunamadı: {exc}")
            return []

    @staticmethod
    def save_custom_pathways(new_pathway: Pathway) -> None:
        existing: Iterable[dict[str, object]]
        if CUSTOM_PATHWAYS_FILE.exists():
            try:
                existing = json.loads(CUSTOM_PATHWAYS_FILE.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                existing = []
        else:
            existing = []
        payload = list(existing) + [asdict(new_pathway)]
        CUSTOM_PATHWAYS_FILE.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    app = AtherosclerosisRiskApp()
    app.mainloop()


if __name__ == "__main__":
    main()
