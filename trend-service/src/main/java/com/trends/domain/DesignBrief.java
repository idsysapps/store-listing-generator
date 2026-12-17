package com.trends.domain;

import io.quarkus.hibernate.orm.panache.PanacheEntityBase;
import jakarta.persistence.*;
import org.hibernate.annotations.JdbcTypeCode;
import org.hibernate.type.SqlTypes;

import java.time.OffsetDateTime;
import java.util.List;

@Entity
@Table(name = "design_briefs")
public class DesignBrief extends PanacheEntityBase {

    @Id
    @GeneratedValue(strategy = GenerationType.IDENTITY)
    public Integer id;

    @Column(name = "concept", nullable = false, columnDefinition = "TEXT")
    public String concept;

    @Column(name = "product_type", nullable = false, length = 50)
    public String productType;

    @Column(name = "specific_products", columnDefinition = "TEXT[]")
    public String[] specificProducts;

    @Column(name = "audience", columnDefinition = "TEXT")
    public String audience;

    @Column(name = "visual_style", columnDefinition = "TEXT")
    public String visualStyle;

    @Column(name = "confidence", nullable = false)
    public Integer confidence;

    @Column(name = "reasoning", columnDefinition = "TEXT")
    public String reasoning;

    @Column(name = "llm_model", length = 100)
    public String llmModel;

    @Column(name = "batch_id", length = 50)
    public String batchId;

    @Column(name = "created_at")
    public OffsetDateTime createdAt;

    @Column(name = "image_key_raw")
    public String imageKeyRaw;

    @Column(name = "image_key_transparent")
    public String imageKeyTransparent;

    @Column(name = "regeneration_feedback", columnDefinition = "TEXT")
    public String regenerationFeedback;

    @Column(name = "layout_type", length = 30)
    public String layoutType;

    @Column(name = "headline_text", columnDefinition = "TEXT")
    public String headlineText;

    @Column(name = "tagline_text", columnDefinition = "TEXT")
    public String taglineText;

    @Column(name = "font_color", length = 20)
    public String fontColor;

    @Column(name = "scene_description", columnDefinition = "TEXT")
    public String sceneDescription;

    @Column(name = "listing_description", columnDefinition = "TEXT")
    public String listingDescription;

    @Column(name = "image_status", length = 30)
    public String imageStatus;

    @Column(name = "image_error", columnDefinition = "TEXT")
    public String imageError;

    // An operator rejection. Null means the design is still in the working list.
    @Column(name = "review_status", length = 20)
    public String reviewStatus;

    @Column(name = "rejection_reason", columnDefinition = "TEXT")
    public String rejectionReason;

    @Column(name = "rejected_at")
    public OffsetDateTime rejectedAt;

    // When an operator finished reading rejection feedback for follow-up work.
    // Null means still untriaged.
    @Column(name = "rejection_feedback_reviewed_at")
    public OffsetDateTime rejectionFeedbackReviewedAt;

    // The voice of the text of the design: 'deadpan', 'loud' or 'cozy'.
    @Column(name = "voice", length = 20)
    public String voice;

    // The look the design is drawn in.
    @Column(name = "style_preset", length = 40)
    public String stylePreset;

    // The family the text of the design is drawn in.
    @Column(name = "font_family", length = 40)
    public String fontFamily;

    // A commercial layout, or null for an ordinary template.
    @Column(name = "silhouette", length = 40)
    public String silhouette;

    @Column(name = "subtitle_text")
    public String subtitleText;

    @Column(name = "footer_text")
    public String footerText;

    @Column(name = "personal_use", nullable = false)
    public Boolean personalUse = false;

    @JdbcTypeCode(SqlTypes.JSON)
    @Column(name = "recommended_materials", columnDefinition = "JSONB")
    public String recommendedMaterials;

    @JdbcTypeCode(SqlTypes.JSON)
    @Column(name = "pricing", columnDefinition = "JSONB")
    public String pricing;

    @OneToMany(mappedBy = "designBrief", fetch = FetchType.LAZY)
    public List<DesignBriefSource> sources;

    public DesignBrief() {}
}
