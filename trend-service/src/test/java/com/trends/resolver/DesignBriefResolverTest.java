package com.trends.resolver;

import com.trends.config.GarmentPreviewColor;
import com.trends.config.ImageStorageConfig;
import com.trends.config.MaterialRecommendationReader;
import com.trends.config.PricingReader;
import com.trends.domain.ActiveSeed;
import com.trends.domain.DesignBrief;
import com.trends.domain.DesignBriefSource;
import com.trends.dto.DesignBriefConnection;
import com.trends.dto.DesignBriefOrderBy;
import com.trends.dto.DesignBriefSummary;
import com.trends.dto.DesignReviewFilter;
import com.trends.dto.BriefPricing;
import com.trends.dto.MaterialRecommendation;
import com.trends.event.CeleryTaskDispatcher;
import com.trends.repository.DesignBriefRepository;
import io.quarkus.security.identity.SecurityIdentity;
import io.smallrye.mutiny.Uni;
import org.eclipse.microprofile.graphql.GraphQLException;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.mockito.InjectMocks;
import org.mockito.Mock;
import org.mockito.MockitoAnnotations;

import java.time.OffsetDateTime;
import java.util.List;

import static org.junit.jupiter.api.Assertions.*;
import static org.mockito.Mockito.*;

class DesignBriefResolverTest {

    @Mock
    DesignBriefRepository designBriefRepository;

    @Mock
    ImageStorageConfig imageStorageConfig;

    @Mock
    MaterialRecommendationReader materialRecommendationReader;

    @Mock
    GarmentPreviewColor garmentPreviewColor;

    @Mock
    PricingReader pricingReader;

    @Mock
    CeleryTaskDispatcher celeryTaskDispatcher;

    @Mock
    SecurityIdentity securityIdentity;

    @InjectMocks
    DesignBriefResolver designBriefResolver;

    @BeforeEach
    void setUp() {
        MockitoAnnotations.openMocks(this);
        when(celeryTaskDispatcher.dispatchGenerateSingleBriefImage(anyInt()))
                .thenReturn(Uni.createFrom().voidItem());
        when(celeryTaskDispatcher.dispatchRegenerateListingDescription(anyInt(), anyString()))
                .thenReturn(Uni.createFrom().item("task-rewrite-1"));
        when(securityIdentity.isAnonymous()).thenReturn(false);
        when(materialRecommendationReader.read(any()))
                .thenReturn(List.of());
        when(garmentPreviewColor.forMaterials(any()))
                .thenReturn(null);
    }

    private DesignBrief makeBrief(int id, String concept, String productType) {
        DesignBrief brief = new DesignBrief();
        brief.id = id;
        brief.concept = concept;
        brief.productType = productType;
        brief.specificProducts = new String[]{"t-shirt", "hoodie"};
        brief.audience = "men 30-50";
        brief.visualStyle = "bold serif text";
        brief.confidence = 85;
        brief.reasoning = "buyer intent + trending";
        brief.llmModel = "llama-3.3-70b-versatile";
        brief.batchId = "2026-10-01";
        brief.createdAt = OffsetDateTime.now();
        brief.sources = List.of();
        return brief;
    }

    private DesignBriefConnection queryBriefs(String productType, String batchId, int limit) throws GraphQLException {
        return designBriefResolver.getDesignBriefs(
                productType, batchId, null, null, null, null, null, null, null, limit, 0,
                DesignBriefOrderBy.CREATED_AT_DESC);
    }

    @Test
    void testGetDesignBriefs_ReturnsRecent() throws GraphQLException {
        DesignBrief brief = makeBrief(1, "Dad Jokes Shirt", "dtf_apparel");
        when(designBriefRepository.findRecentPaginated(10, 0, DesignBriefOrderBy.CREATED_AT_DESC)).thenReturn(List.of(brief));
        when(designBriefRepository.countAll()).thenReturn(1L);

        DesignBriefConnection result = queryBriefs(null, null, 10);

        assertEquals(1, result.getItems().size());
        assertEquals("Dad Jokes Shirt", result.getItems().get(0).getConcept());
        assertEquals("dtf_apparel", result.getItems().get(0).getProductType());
        assertEquals(85, result.getItems().get(0).getConfidence());
        assertEquals(List.of("t-shirt", "hoodie"), result.getItems().get(0).getSpecificProducts());
        assertEquals(1, result.getPageInfo().getTotalCount());
        assertFalse(result.getPageInfo().getHasNextPage());
        assertFalse(result.getPageInfo().getHasPreviousPage());
    }

    @Test
    void testGetDesignBriefs_ReturnsTheRecommendedMaterials() throws GraphQLException {
        // The substrates a brief should be printed on were stored with the
        // brief and dropped on the way to the client (issue #215).
        DesignBrief brief = makeBrief(1, "Dad Jokes Shirt", "dtf_apparel");
        brief.recommendedMaterials = "[{\"external_id\":\"bc3001-white\"}]";
        MaterialRecommendation recommendation =
                new MaterialRecommendation("bc3001-white", "Bella Canvas 3001", "White", "t-shirt", 4.5);
        when(materialRecommendationReader.read(brief.recommendedMaterials))
                .thenReturn(List.of(recommendation));
        when(designBriefRepository.findRecentPaginated(10, 0, DesignBriefOrderBy.CREATED_AT_DESC))
                .thenReturn(List.of(brief));
        when(designBriefRepository.countAll()).thenReturn(1L);

        DesignBriefConnection result = queryBriefs(null, null, 10);

        List<MaterialRecommendation> materials = result.getItems().get(0).getRecommendedMaterials();
        assertEquals(1, materials.size());
        assertEquals("bc3001-white", materials.get(0).getExternalId());
        assertEquals("Bella Canvas 3001", materials.get(0).getName());
    }

    @Test
    void testGetDesignBriefs_ReturnsTheGarmentPreviewBackgroundColour() throws GraphQLException {
        // The client renders the transparent artwork on the shirt colour, so the
        // brief has to say what that colour is (issue #303).
        DesignBrief brief = makeBrief(1, "Dad Jokes Shirt", "dtf_apparel");
        brief.recommendedMaterials = "[{\"external_id\":\"shirt-jet-black-m\",\"color\":\"Jet Black\"}]";
        MaterialRecommendation recommendation =
                new MaterialRecommendation("shirt-jet-black-m", "Core Adult", "Jet Black", "t-shirt", 2.39);
        when(materialRecommendationReader.read(brief.recommendedMaterials))
                .thenReturn(List.of(recommendation));
        when(garmentPreviewColor.forMaterials(List.of(recommendation))).thenReturn("#0B0B0B");
        when(designBriefRepository.findRecentPaginated(10, 0, DesignBriefOrderBy.CREATED_AT_DESC))
                .thenReturn(List.of(brief));
        when(designBriefRepository.countAll()).thenReturn(1L);

        DesignBriefConnection result = queryBriefs(null, null, 10);

        assertEquals("#0B0B0B", result.getItems().get(0).getPreviewBackgroundColor());
    }

    @Test
    void testGetDesignBriefs_ReturnsThePricingSnapshot() throws GraphQLException {
        DesignBrief brief = makeBrief(1, "Dad Jokes Shirt", "dtf_apparel");
        brief.pricing = "{\"effective_positioning\":\"standard\"}";
        BriefPricing pricing = new BriefPricing();
        pricing.setEffectivePositioning("standard");
        pricing.setStatus("ok");
        when(pricingReader.read(brief.pricing)).thenReturn(pricing);
        when(designBriefRepository.findRecentPaginated(10, 0, DesignBriefOrderBy.CREATED_AT_DESC))
                .thenReturn(List.of(brief));
        when(designBriefRepository.countAll()).thenReturn(1L);

        DesignBriefConnection result = queryBriefs(null, null, 10);

        assertNotNull(result.getItems().get(0).getPricing());
        assertEquals("standard", result.getItems().get(0).getPricing().getEffectivePositioning());
        assertEquals("ok", result.getItems().get(0).getPricing().getStatus());
    }

    @Test
    void testGetDesignBriefs_ReturnsTheListingDescription() throws GraphQLException {
        DesignBrief brief = makeBrief(1, "Coffee Shirt", "dtf_apparel");
        brief.listingDescription = "A white t-shirt for coffee lovers, featuring a warm "
                + "coffee-inspired design for slow mornings.";
        when(designBriefRepository.findRecentPaginated(10, 0, DesignBriefOrderBy.CREATED_AT_DESC))
                .thenReturn(List.of(brief));
        when(designBriefRepository.countAll()).thenReturn(1L);

        DesignBriefConnection result = queryBriefs(null, null, 10);

        assertEquals("A white t-shirt for coffee lovers, featuring a warm "
                + "coffee-inspired design for slow mornings.",
                result.getItems().get(0).getListingDescription());
    }

    @Test
    void testGetDesignBriefs_ReturnsTheImageAttentionState() throws GraphQLException {
        DesignBrief brief = makeBrief(1, "Coffee Shirt", "dtf_apparel");
        brief.imageStatus = "needs_attention";
        brief.imageError = "The illustration came back as a product.";
        when(designBriefRepository.findRecentPaginated(10, 0, DesignBriefOrderBy.CREATED_AT_DESC))
                .thenReturn(List.of(brief));
        when(designBriefRepository.countAll()).thenReturn(1L);

        DesignBriefConnection result = queryBriefs(null, null, 10);

        assertEquals("needs_attention", result.getItems().get(0).getImageStatus());
        assertEquals("The illustration came back as a product.",
                result.getItems().get(0).getImageError());
    }

    @Test
    void testGetDesignBriefs_WithoutRecommendedMaterialsReturnsAnEmptyList()
            throws GraphQLException {
        DesignBrief brief = makeBrief(1, "Dad Jokes Shirt", "dtf_apparel");
        when(designBriefRepository.findRecentPaginated(10, 0, DesignBriefOrderBy.CREATED_AT_DESC))
                .thenReturn(List.of(brief));
        when(designBriefRepository.countAll()).thenReturn(1L);

        DesignBriefConnection result = queryBriefs(null, null, 10);

        assertTrue(result.getItems().get(0).getRecommendedMaterials().isEmpty());
    }

    @Test
    void testGetDesignBriefs_FiltersByProductType() throws GraphQLException {
        DesignBrief brief = makeBrief(1, "Coffee Mug Design", "sublimation");
        when(designBriefRepository.findWithFilters(
                "sublimation", null, null, null, null, null, null, null, null, 10, 0, DesignBriefOrderBy.CREATED_AT_DESC))
                .thenReturn(List.of(brief));
        when(designBriefRepository.countWithFilters(
                "sublimation", null, null, null, null, null, null, null))
                .thenReturn(1L);

        DesignBriefConnection result = queryBriefs("sublimation", null, 10);

        assertEquals(1, result.getItems().size());
        assertEquals("sublimation", result.getItems().get(0).getProductType());
    }

    @Test
    void testGetDesignBriefs_FiltersByBatchId() throws GraphQLException {
        DesignBrief brief = makeBrief(1, "Test Brief", "dtf_apparel");
        when(designBriefRepository.findWithFilters(
                null, "2026-10-01", null, null, null, null, null, null, null, 10, 0, DesignBriefOrderBy.CREATED_AT_DESC))
                .thenReturn(List.of(brief));
        when(designBriefRepository.countWithFilters(
                null, "2026-10-01", null, null, null, null, null, null))
                .thenReturn(1L);

        DesignBriefConnection result = queryBriefs(null, "2026-10-01", 10);

        assertEquals(1, result.getItems().size());
    }

    @Test
    void testGetDesignBriefs_IncludesSourceSeeds() throws GraphQLException {
        DesignBrief brief = makeBrief(1, "Dad Jokes Shirt", "dtf_apparel");

        ActiveSeed seed1 = new ActiveSeed();
        seed1.id = 10;
        seed1.query = "dad jokes";

        ActiveSeed seed2 = new ActiveSeed();
        seed2.id = 20;
        seed2.query = "funny t-shirt";

        DesignBriefSource src1 = new DesignBriefSource();
        src1.activeSeed = seed1;
        DesignBriefSource src2 = new DesignBriefSource();
        src2.activeSeed = seed2;

        brief.sources = List.of(src1, src2);

        when(designBriefRepository.findRecentPaginated(10, 0, DesignBriefOrderBy.CREATED_AT_DESC)).thenReturn(List.of(brief));
        when(designBriefRepository.countAll()).thenReturn(1L);

        DesignBriefConnection result = queryBriefs(null, null, 10);

        assertEquals(1, result.getItems().size());
        assertEquals(List.of("dad jokes", "funny t-shirt"), result.getItems().get(0).getSourceSeeds());
    }

    @Test
    void testGetDesignBriefs_EmptySourcesWhenNone() throws GraphQLException {
        DesignBrief brief = makeBrief(1, "Solo Brief", "sticker_vinyl");
        brief.sources = List.of();

        when(designBriefRepository.findRecentPaginated(10, 0, DesignBriefOrderBy.CREATED_AT_DESC)).thenReturn(List.of(brief));
        when(designBriefRepository.countAll()).thenReturn(1L);

        DesignBriefConnection result = queryBriefs(null, null, 10);

        assertEquals(1, result.getItems().size());
        assertTrue(result.getItems().get(0).getSourceSeeds().isEmpty());
    }

    @Test
    void testGetDesignBriefs_NullSpecificProducts() throws GraphQLException {
        DesignBrief brief = makeBrief(1, "Null Products", "dtf_apparel");
        brief.specificProducts = null;

        when(designBriefRepository.findRecentPaginated(10, 0, DesignBriefOrderBy.CREATED_AT_DESC)).thenReturn(List.of(brief));
        when(designBriefRepository.countAll()).thenReturn(1L);

        DesignBriefConnection result = queryBriefs(null, null, 10);

        assertEquals(1, result.getItems().size());
        assertTrue(result.getItems().get(0).getSpecificProducts().isEmpty());
    }

    @Test
    void testGetDesignBriefs_IncludesImageKeysAndUrls() throws GraphQLException {
        DesignBrief brief = makeBrief(1, "Skeleton Yoga", "dtf_apparel");
        brief.imageKeyRaw = "designs/2026/09/dtf_apparel/1_raw.png";
        brief.imageKeyTransparent = "designs/2026/09/dtf_apparel/1_transparent.png";

        when(designBriefRepository.findRecentPaginated(10, 0, DesignBriefOrderBy.CREATED_AT_DESC)).thenReturn(List.of(brief));
        when(designBriefRepository.countAll()).thenReturn(1L);
        when(imageStorageConfig.buildUrl("designs/2026/09/dtf_apparel/1_raw.png"))
                .thenReturn("https://minio.local:9000/designs/designs/2026/09/dtf_apparel/1_raw.png");
        when(imageStorageConfig.buildUrl("designs/2026/09/dtf_apparel/1_transparent.png"))
                .thenReturn("https://minio.local:9000/designs/designs/2026/09/dtf_apparel/1_transparent.png");

        DesignBriefConnection result = queryBriefs(null, null, 10);

        assertEquals(1, result.getItems().size());
        assertEquals("designs/2026/09/dtf_apparel/1_raw.png", result.getItems().get(0).getImageKeyRaw());
        assertEquals("designs/2026/09/dtf_apparel/1_transparent.png", result.getItems().get(0).getImageKeyTransparent());
        assertNotNull(result.getItems().get(0).getImageUrl());
        assertNotNull(result.getItems().get(0).getImageTransparentUrl());
    }

    @Test
    void testGetDesignBriefs_NullImageKeysWhenNotGenerated() throws GraphQLException {
        DesignBrief brief = makeBrief(1, "No Image Brief", "sublimation");
        brief.imageKeyRaw = null;
        brief.imageKeyTransparent = null;

        when(designBriefRepository.findRecentPaginated(10, 0, DesignBriefOrderBy.CREATED_AT_DESC)).thenReturn(List.of(brief));
        when(designBriefRepository.countAll()).thenReturn(1L);

        DesignBriefConnection result = queryBriefs(null, null, 10);

        assertEquals(1, result.getItems().size());
        assertNull(result.getItems().get(0).getImageKeyRaw());
        assertNull(result.getItems().get(0).getImageKeyTransparent());
    }

    @Test
    void testGetDesignBriefs_PaginationHasNextPage() throws GraphQLException {
        DesignBrief brief = makeBrief(1, "Page 1 Brief", "dtf_apparel");
        when(designBriefRepository.findRecentPaginated(10, 0, DesignBriefOrderBy.CREATED_AT_DESC)).thenReturn(List.of(brief));
        when(designBriefRepository.countAll()).thenReturn(25L);

        DesignBriefConnection result = queryBriefs(null, null, 10);

        assertEquals(1, result.getItems().size());
        assertTrue(result.getPageInfo().getHasNextPage());
        assertFalse(result.getPageInfo().getHasPreviousPage());
        assertEquals(25, result.getPageInfo().getTotalCount());
    }

    @Test
    void testGetDesignBriefs_PaginationWithOffset() throws GraphQLException {
        DesignBrief brief = makeBrief(2, "Page 2 Brief", "dtf_apparel");
        when(designBriefRepository.findRecentPaginated(10, 10, DesignBriefOrderBy.CREATED_AT_DESC)).thenReturn(List.of(brief));
        when(designBriefRepository.countAll()).thenReturn(25L);

        DesignBriefConnection result = designBriefResolver.getDesignBriefs(
                null, null, null, null, null, null, null, null, null, 10, 10, DesignBriefOrderBy.CREATED_AT_DESC);

        assertEquals(1, result.getItems().size());
        assertTrue(result.getPageInfo().getHasNextPage());
        assertTrue(result.getPageInfo().getHasPreviousPage());
        assertEquals(25, result.getPageInfo().getTotalCount());
    }

    @Test
    void testGetDesignBriefs_LimitZeroReturnsCountOnly() throws GraphQLException {
        when(designBriefRepository.countWithFilters(
                null, null, null, null, null, null, null, null))
                .thenReturn(42L);

        DesignBriefConnection result = designBriefResolver.getDesignBriefs(
                null, null, null, null, null, null, null, null, null, 0, 0, DesignBriefOrderBy.CREATED_AT_DESC);

        assertTrue(result.getItems().isEmpty());
        assertEquals(42, result.getPageInfo().getTotalCount());
        verify(designBriefRepository, never()).findRecentPaginated(anyInt(), anyInt(), any(DesignBriefOrderBy.class));
    }

    @Test
    void testGetDesignBriefs_LimitCappedAt100() throws GraphQLException {
        when(designBriefRepository.findRecentPaginated(100, 0, DesignBriefOrderBy.CREATED_AT_DESC)).thenReturn(List.of());
        when(designBriefRepository.countAll()).thenReturn(0L);

        designBriefResolver.getDesignBriefs(
                null, null, null, null, null, null, null, null, null, 500, 0, DesignBriefOrderBy.CREATED_AT_DESC);

        verify(designBriefRepository).findRecentPaginated(100, 0, DesignBriefOrderBy.CREATED_AT_DESC);
    }

    @Test
    void testRequestRegeneration_ClearsImageKeysAndStoresFeedback() throws GraphQLException {
        DesignBrief brief = makeBrief(1, "Skeleton Yoga", "dtf_apparel");
        brief.imageKeyRaw = "designs/2026/09/dtf_apparel/1_raw.png";
        brief.imageKeyTransparent = "designs/2026/09/dtf_apparel/1_transparent.png";
        brief.imageStatus = "needs_attention";
        brief.imageError = "The illustration came back as a product.";

        when(designBriefRepository.findById(1L)).thenReturn(brief);

        DesignBriefSummary result = designBriefResolver.requestRegeneration(
                1, "Make the skeleton more cartoonish, use brighter colors", null, null);

        assertNotNull(result);
        assertNull(brief.imageKeyRaw);
        assertNull(brief.imageKeyTransparent);
        assertEquals("pending", brief.imageStatus);
        assertNull(brief.imageError);
        assertEquals("Make the skeleton more cartoonish, use brighter colors",
                brief.regenerationFeedback);
        verify(designBriefRepository).persist(brief);
    }

    @Test
    void testGetDesignBriefs_ExposesTheLookTheVoiceAndTheType() throws GraphQLException {
        // The operator picks the designs they like out of a spread, and the
        // spread is told apart by the look and the voice (issue #228).
        DesignBrief brief = makeBrief(1, "Dad Jokes Shirt", "dtf_apparel");
        brief.voice = "deadpan";
        brief.stylePreset = "halftone_comic";
        brief.fontFamily = "anton";
        when(designBriefRepository.findRecentPaginated(10, 0, DesignBriefOrderBy.CREATED_AT_DESC))
                .thenReturn(List.of(brief));
        when(designBriefRepository.countAll()).thenReturn(1L);

        DesignBriefConnection result = queryBriefs(null, null, 10);

        DesignBriefSummary summary = result.getItems().get(0);
        assertEquals("deadpan", summary.getVoice());
        assertEquals("halftone_comic", summary.getStylePreset());
        assertEquals("anton", summary.getFontFamily());
    }

    @Test
    void testRequestRegeneration_ChangesTheLookAndTheVoice() throws GraphQLException {
        // The same design in another look is a render away, so the curation
        // can compare them (issue #228).
        DesignBrief brief = makeBrief(1, "Skeleton Yoga", "dtf_apparel");
        brief.voice = "deadpan";
        brief.stylePreset = "halftone_comic";
        brief.fontFamily = "anton";
        when(designBriefRepository.findById(1L)).thenReturn(brief);

        designBriefResolver.requestRegeneration(1, "another look", "art_nouveau", "cozy");

        assertEquals("art_nouveau", brief.stylePreset);
        assertEquals("cozy", brief.voice);
        // The type follows the look, so the family that was stored is not the
        // family that will be drawn.
        assertNull(brief.fontFamily);
        verify(designBriefRepository).persist(brief);
    }

    @Test
    void testRequestRegeneration_RejectsAnUnknownStylePreset() throws GraphQLException {
        DesignBrief brief = makeBrief(1, "Skeleton Yoga", "dtf_apparel");
        brief.personalUse = false;
        brief.stylePreset = "halftone_comic";
        brief.imageStatus = "complete";
        when(designBriefRepository.findById(1L)).thenReturn(brief);

        DesignBriefSummary result = designBriefResolver.requestRegeneration(
                1, "look", "not_a_look", null);

        assertEquals("halftone_comic", brief.stylePreset);
        assertEquals("complete", brief.imageStatus);
        assertNotNull(result);
        verify(designBriefRepository, never()).persist(brief);
        verify(celeryTaskDispatcher, never()).dispatchGenerateSingleBriefImage(anyInt());
    }

    @Test
    void testRequestRegeneration_RejectsPersonalLookOnSellableBrief() throws GraphQLException {
        DesignBrief brief = makeBrief(1, "Skeleton Yoga", "dtf_apparel");
        brief.personalUse = false;
        brief.stylePreset = "vintage_screenprint";
        when(designBriefRepository.findById(1L)).thenReturn(brief);

        designBriefResolver.requestRegeneration(1, "look", "photorealistic", null);

        assertEquals("vintage_screenprint", brief.stylePreset);
        verify(celeryTaskDispatcher, never()).dispatchGenerateSingleBriefImage(anyInt());
    }

    @Test
    void testRequestRegeneration_KeepsTheLookWhenNoneIsGiven() throws GraphQLException {
        DesignBrief brief = makeBrief(1, "Skeleton Yoga", "dtf_apparel");
        brief.voice = "deadpan";
        brief.stylePreset = "halftone_comic";
        brief.fontFamily = "anton";
        when(designBriefRepository.findById(1L)).thenReturn(brief);

        designBriefResolver.requestRegeneration(1, "brighter colours", null, null);

        assertEquals("halftone_comic", brief.stylePreset);
        assertEquals("deadpan", brief.voice);
        assertEquals("anton", brief.fontFamily);
    }

    @Test
    void testRequestRegeneration_ReturnsNullForMissingBrief() throws GraphQLException {
        when(designBriefRepository.findById(999L)).thenReturn(null);

        DesignBriefSummary result = designBriefResolver.requestRegeneration(
                999, "some feedback", null, null);

        assertNull(result);
    }

    @Test
    void testRequestRegeneration_DispatchesCeleryTask() throws GraphQLException {
        DesignBrief brief = makeBrief(1, "Skeleton Yoga", "dtf_apparel");
        brief.imageKeyRaw = "designs/2026/09/dtf_apparel/1_raw.png";
        brief.imageKeyTransparent = "designs/2026/09/dtf_apparel/1_transparent.png";

        when(designBriefRepository.findById(1L)).thenReturn(brief);

        designBriefResolver.requestRegeneration(1, "brighter colors", null, null);

        verify(celeryTaskDispatcher).dispatchGenerateSingleBriefImage(1);
    }

    @Test
    void testRequestRegeneration_DoesNotDispatchForMissingBrief() throws GraphQLException {
        when(designBriefRepository.findById(999L)).thenReturn(null);

        designBriefResolver.requestRegeneration(999, "some feedback", null, null);

        verify(celeryTaskDispatcher, never()).dispatchGenerateSingleBriefImage(anyInt());
    }

    @Test
    void testRequestRegeneration_WorksWithNullFeedback() throws GraphQLException {
        DesignBrief brief = makeBrief(1, "Skeleton Yoga", "dtf_apparel");
        brief.imageKeyRaw = "designs/2026/09/dtf_apparel/1_raw.png";

        when(designBriefRepository.findById(1L)).thenReturn(brief);

        DesignBriefSummary result = designBriefResolver.requestRegeneration(1, null, null, null);

        assertNotNull(result);
        assertNull(brief.imageKeyRaw);
        assertNull(brief.regenerationFeedback);
    }

    // --- Advanced filter tests ---

    @Test
    void testGetDesignBriefs_FiltersByDateRange() throws GraphQLException {
        DesignBrief brief = makeBrief(1, "Holiday Shirt", "dtf_apparel");
        when(designBriefRepository.findWithFilters(
                null, null, "2026-09-01", "2026-09-30",
                null, null, null, null, null, 10, 0, DesignBriefOrderBy.CREATED_AT_DESC))
                .thenReturn(List.of(brief));
        when(designBriefRepository.countWithFilters(
                null, null, "2026-09-01", "2026-09-30",
                null, null, null, null))
                .thenReturn(1L);

        DesignBriefConnection result = designBriefResolver.getDesignBriefs(
                null, null, "2026-09-01", "2026-09-30",
                null, null, null, null, null, 10, 0, DesignBriefOrderBy.CREATED_AT_DESC);

        assertEquals(1, result.getItems().size());
    }

    @Test
    void testGetDesignBriefs_FiltersByMinConfidence() throws GraphQLException {
        DesignBrief brief = makeBrief(1, "High Confidence", "dtf_apparel");
        brief.confidence = 90;
        when(designBriefRepository.findWithFilters(
                null, null, null, null, 80, null, null, null, null, 10, 0, DesignBriefOrderBy.CREATED_AT_DESC))
                .thenReturn(List.of(brief));
        when(designBriefRepository.countWithFilters(
                null, null, null, null, 80, null, null, null))
                .thenReturn(1L);

        DesignBriefConnection result = designBriefResolver.getDesignBriefs(
                null, null, null, null, 80, null, null, null, null, 10, 0, DesignBriefOrderBy.CREATED_AT_DESC);

        assertEquals(1, result.getItems().size());
        assertEquals(90, result.getItems().get(0).getConfidence());
    }

    @Test
    void testGetDesignBriefs_FiltersByConfidenceRange() throws GraphQLException {
        DesignBrief brief = makeBrief(1, "Mid Confidence", "dtf_apparel");
        brief.confidence = 75;
        when(designBriefRepository.findWithFilters(
                null, null, null, null, 70, 80, null, null, null, 10, 0, DesignBriefOrderBy.CREATED_AT_DESC))
                .thenReturn(List.of(brief));
        when(designBriefRepository.countWithFilters(
                null, null, null, null, 70, 80, null, null))
                .thenReturn(1L);

        DesignBriefConnection result = designBriefResolver.getDesignBriefs(
                null, null, null, null, 70, 80, null, null, null, 10, 0, DesignBriefOrderBy.CREATED_AT_DESC);

        assertEquals(1, result.getItems().size());
    }

    @Test
    void testGetDesignBriefs_FiltersBySourceSeeds() throws GraphQLException {
        DesignBrief brief = makeBrief(1, "Dad Jokes Shirt", "dtf_apparel");
        when(designBriefRepository.findWithFilters(
                null, null, null, null, null, null,
                List.of("dad jokes", "funny shirts"), null, null, 10, 0, DesignBriefOrderBy.CREATED_AT_DESC))
                .thenReturn(List.of(brief));
        when(designBriefRepository.countWithFilters(
                null, null, null, null, null, null,
                List.of("dad jokes", "funny shirts"), null))
                .thenReturn(1L);

        DesignBriefConnection result = designBriefResolver.getDesignBriefs(
                null, null, null, null, null, null,
                List.of("dad jokes", "funny shirts"), null, null, 10, 0, DesignBriefOrderBy.CREATED_AT_DESC);

        assertEquals(1, result.getItems().size());
    }

    @Test
    void testGetDesignBriefs_FiltersBySpecificProducts() throws GraphQLException {
        DesignBrief brief = makeBrief(1, "Mug Design", "sublimation");
        when(designBriefRepository.findWithFilters(
                null, null, null, null, null, null, null,
                List.of("mug", "tumbler"), null, 10, 0, DesignBriefOrderBy.CREATED_AT_DESC))
                .thenReturn(List.of(brief));
        when(designBriefRepository.countWithFilters(
                null, null, null, null, null, null, null, null))
                .thenReturn(1L);

        DesignBriefConnection result = designBriefResolver.getDesignBriefs(
                null, null, null, null, null, null, null,
                List.of("mug", "tumbler"), null, 10, 0, DesignBriefOrderBy.CREATED_AT_DESC);

        assertEquals(1, result.getItems().size());
    }

    @Test
    void testGetDesignBriefs_FiltersByAudienceContains() throws GraphQLException {
        DesignBrief brief = makeBrief(1, "Yoga Design", "dtf_apparel");
        brief.audience = "yoga enthusiasts who love dark humor";
        when(designBriefRepository.findWithFilters(
                null, null, null, null, null, null, null, null, "yoga", 10, 0, DesignBriefOrderBy.CREATED_AT_DESC))
                .thenReturn(List.of(brief));
        when(designBriefRepository.countWithFilters(
                null, null, null, null, null, null, null, "yoga"))
                .thenReturn(1L);

        DesignBriefConnection result = designBriefResolver.getDesignBriefs(
                null, null, null, null, null, null, null, null, "yoga", 10, 0, DesignBriefOrderBy.CREATED_AT_DESC);

        assertEquals(1, result.getItems().size());
    }

    @Test
    void testGetDesignBriefs_CombinedFilters() throws GraphQLException {
        DesignBrief brief = makeBrief(1, "Premium DTF", "dtf_apparel");
        brief.confidence = 90;
        when(designBriefRepository.findWithFilters(
                "dtf_apparel", null, "2026-09-01", null, 80, null, null, null, null, 10, 0, DesignBriefOrderBy.CREATED_AT_DESC))
                .thenReturn(List.of(brief));
        when(designBriefRepository.countWithFilters(
                "dtf_apparel", null, "2026-09-01", null, 80, null, null, null))
                .thenReturn(1L);

        DesignBriefConnection result = designBriefResolver.getDesignBriefs(
                "dtf_apparel", null, "2026-09-01", null, 80, null, null, null, null, 10, 0, DesignBriefOrderBy.CREATED_AT_DESC);

        assertEquals(1, result.getItems().size());
        assertEquals("dtf_apparel", result.getItems().get(0).getProductType());
    }

    @Test
    void testGetDesignBriefs_EmptyStringsTreatedAsNull() throws GraphQLException {
        DesignBrief brief = makeBrief(1, "Test Brief", "dtf_apparel");
        when(designBriefRepository.findRecentPaginated(10, 0, DesignBriefOrderBy.CREATED_AT_DESC)).thenReturn(List.of(brief));
        when(designBriefRepository.countAll()).thenReturn(1L);

        DesignBriefConnection result = designBriefResolver.getDesignBriefs(
                "", "", "", "", null, null, null, null, "", 10, 0, DesignBriefOrderBy.CREATED_AT_DESC);

        assertEquals(1, result.getItems().size());
        verify(designBriefRepository).findRecentPaginated(10, 0, DesignBriefOrderBy.CREATED_AT_DESC);
    }

    @Test
    void testGetDesignBriefs_EmptyStringListsTreatedAsNull() throws GraphQLException {
        DesignBrief brief = makeBrief(1, "Test Brief", "dtf_apparel");
        when(designBriefRepository.findRecentPaginated(20, 0, DesignBriefOrderBy.CREATED_AT_DESC)).thenReturn(List.of(brief));
        when(designBriefRepository.countAll()).thenReturn(1L);

        DesignBriefConnection result = designBriefResolver.getDesignBriefs(
                "", "", "", "", null, null,
                List.of(""), List.of(""), "", 20, 0, DesignBriefOrderBy.CREATED_AT_DESC);

        assertEquals(1, result.getItems().size());
        verify(designBriefRepository).findRecentPaginated(20, 0, DesignBriefOrderBy.CREATED_AT_DESC);
    }

    // --- OrderBy tests ---

    @Test
    void testGetDesignBriefs_OrderByConfidenceDesc() throws GraphQLException {
        DesignBrief brief = makeBrief(1, "High Confidence", "dtf_apparel");
        when(designBriefRepository.findRecentPaginated(10, 0, DesignBriefOrderBy.CONFIDENCE_DESC))
                .thenReturn(List.of(brief));
        when(designBriefRepository.countAll()).thenReturn(1L);

        DesignBriefConnection result = designBriefResolver.getDesignBriefs(
                null, null, null, null, null, null, null, null, null, 10, 0,
                DesignBriefOrderBy.CONFIDENCE_DESC);

        assertEquals(1, result.getItems().size());
        verify(designBriefRepository).findRecentPaginated(10, 0, DesignBriefOrderBy.CONFIDENCE_DESC);
    }

    @Test
    void testGetDesignBriefs_OrderByConfidenceDescWithFilters() throws GraphQLException {
        DesignBrief brief = makeBrief(1, "High Confidence DTF", "dtf_apparel");
        when(designBriefRepository.findWithFilters(
                "dtf_apparel", null, null, null, null, null, null, null, null, 10, 0,
                DesignBriefOrderBy.CONFIDENCE_DESC))
                .thenReturn(List.of(brief));
        when(designBriefRepository.countWithFilters(
                "dtf_apparel", null, null, null, null, null, null, null))
                .thenReturn(1L);

        DesignBriefConnection result = designBriefResolver.getDesignBriefs(
                "dtf_apparel", null, null, null, null, null, null, null, null, 10, 0,
                DesignBriefOrderBy.CONFIDENCE_DESC);

        assertEquals(1, result.getItems().size());
        verify(designBriefRepository).findWithFilters(
                "dtf_apparel", null, null, null, null, null, null, null, null, 10, 0,
                DesignBriefOrderBy.CONFIDENCE_DESC);
    }

    @Test
    void testGetDesignBriefs_OrderByConfidenceAsc() throws GraphQLException {
        DesignBrief brief = makeBrief(1, "Low Confidence", "dtf_apparel");
        when(designBriefRepository.findRecentPaginated(10, 0, DesignBriefOrderBy.CONFIDENCE_ASC))
                .thenReturn(List.of(brief));
        when(designBriefRepository.countAll()).thenReturn(1L);

        DesignBriefConnection result = designBriefResolver.getDesignBriefs(
                null, null, null, null, null, null, null, null, null, 10, 0,
                DesignBriefOrderBy.CONFIDENCE_ASC);

        assertEquals(1, result.getItems().size());
        verify(designBriefRepository).findRecentPaginated(10, 0, DesignBriefOrderBy.CONFIDENCE_ASC);
    }

    @Test
    void testGetDesignBriefs_OrderByCreatedAtAsc() throws GraphQLException {
        DesignBrief brief = makeBrief(1, "Oldest First", "dtf_apparel");
        when(designBriefRepository.findRecentPaginated(10, 0, DesignBriefOrderBy.CREATED_AT_ASC))
                .thenReturn(List.of(brief));
        when(designBriefRepository.countAll()).thenReturn(1L);

        DesignBriefConnection result = designBriefResolver.getDesignBriefs(
                null, null, null, null, null, null, null, null, null, 10, 0,
                DesignBriefOrderBy.CREATED_AT_ASC);

        assertEquals(1, result.getItems().size());
        verify(designBriefRepository).findRecentPaginated(10, 0, DesignBriefOrderBy.CREATED_AT_ASC);
    }

    @Test
    void testGetDesignBriefs_NullOrderByDefaultsToCreatedAtDesc() throws GraphQLException {
        DesignBrief brief = makeBrief(1, "Default Order", "dtf_apparel");
        when(designBriefRepository.findRecentPaginated(10, 0, DesignBriefOrderBy.CREATED_AT_DESC))
                .thenReturn(List.of(brief));
        when(designBriefRepository.countAll()).thenReturn(1L);

        DesignBriefConnection result = designBriefResolver.getDesignBriefs(
                null, null, null, null, null, null, null, null, null, 10, 0, null);

        assertEquals(1, result.getItems().size());
        verify(designBriefRepository).findRecentPaginated(10, 0, DesignBriefOrderBy.CREATED_AT_DESC);
    }

    @Test
    void testGetDesignBriefs_ThrowsAuthenticationRequired_WhenAnonymous() {
        when(securityIdentity.isAnonymous()).thenReturn(true);

        GraphQLException ex = assertThrows(GraphQLException.class,
                () -> queryBriefs(null, null, 10));
        assertEquals("Authentication required", ex.getMessage());
    }

    @Test
    void testRequestRegeneration_ThrowsAuthenticationRequired_WhenAnonymous() {
        when(securityIdentity.isAnonymous()).thenReturn(true);

        GraphQLException ex = assertThrows(GraphQLException.class,
                () -> designBriefResolver.requestRegeneration(1, "feedback", null, null));
        assertEquals("Authentication required", ex.getMessage());
    }

    @Test
    void testRegenerateListingDescription_DispatchesAndReturnsCurrentBrief() throws GraphQLException {
        DesignBrief brief = makeBrief(7, "Powered by Coffee", "dtf_apparel");
        brief.listingDescription = "Old copy.";
        when(designBriefRepository.findById(7L)).thenReturn(brief);

        DesignBriefSummary result = designBriefResolver.regenerateListingDescription(
                7, "  Mention Sunday mornings.  ");

        assertNotNull(result);
        assertEquals("Old copy.", result.getListingDescription());
        verify(celeryTaskDispatcher).dispatchRegenerateListingDescription(7, "Mention Sunday mornings.");
    }

    @Test
    void testRegenerateListingDescription_AllowsBlankGuidance() throws GraphQLException {
        DesignBrief brief = makeBrief(7, "Powered by Coffee", "dtf_apparel");
        brief.listingDescription = "Old copy.";
        when(designBriefRepository.findById(7L)).thenReturn(brief);

        DesignBriefSummary result = designBriefResolver.regenerateListingDescription(7, "   ");

        assertNotNull(result);
        assertEquals("Old copy.", result.getListingDescription());
        verify(celeryTaskDispatcher).dispatchRegenerateListingDescription(7, "");
    }

    @Test
    void testRegenerateListingDescription_ReturnsNullForMissingBrief() throws GraphQLException {
        when(designBriefRepository.findById(999L)).thenReturn(null);

        DesignBriefSummary result = designBriefResolver.regenerateListingDescription(
                999, "Mention Sunday mornings.");

        assertNull(result);
        verify(celeryTaskDispatcher, never()).dispatchRegenerateListingDescription(anyInt(), anyString());
    }

    @Test
    void testRegenerateListingDescription_ThrowsAuthenticationRequired_WhenAnonymous() {
        when(securityIdentity.isAnonymous()).thenReturn(true);

        GraphQLException ex = assertThrows(GraphQLException.class,
                () -> designBriefResolver.regenerateListingDescription(7, "Mention Sunday mornings."));
        assertEquals("Authentication required", ex.getMessage());
    }

    @Test
    void testRejectDesign_KeepsTheImageAndStoresTheReason() throws GraphQLException {
        DesignBrief brief = makeBrief(1, "Skeleton Yoga", "dtf_apparel");
        brief.imageKeyRaw = "designs/2026/09/dtf_apparel/1_raw.png";
        brief.imageKeyTransparent = "designs/2026/09/dtf_apparel/1_transparent.png";
        brief.imageStatus = "complete";
        when(designBriefRepository.findById(1L)).thenReturn(brief);

        DesignBriefSummary result = designBriefResolver.rejectDesign(
                1, "  the rabbit is a generic substitute  ");

        assertNotNull(result);
        assertEquals("designs/2026/09/dtf_apparel/1_raw.png", brief.imageKeyRaw);
        assertEquals("designs/2026/09/dtf_apparel/1_transparent.png", brief.imageKeyTransparent);
        assertEquals("complete", brief.imageStatus);
        assertEquals("rejected", brief.reviewStatus);
        assertEquals("the rabbit is a generic substitute", brief.rejectionReason);
        assertNotNull(brief.rejectedAt);
        assertEquals("rejected", result.getReviewStatus());
        assertEquals("the rabbit is a generic substitute", result.getRejectionReason());
        verify(designBriefRepository).persist(brief);
    }

    @Test
    void testRejectDesign_BlankReasonIsStoredAsNull() throws GraphQLException {
        DesignBrief brief = makeBrief(1, "Skeleton Yoga", "dtf_apparel");
        brief.rejectionReason = "an older reason";
        when(designBriefRepository.findById(1L)).thenReturn(brief);

        designBriefResolver.rejectDesign(1, "   ");

        assertEquals("rejected", brief.reviewStatus);
        assertNull(brief.rejectionReason);
        assertNotNull(brief.rejectedAt);
    }

    @Test
    void testRejectDesign_ClearsFeedbackReviewedTimestamp() throws GraphQLException {
        DesignBrief brief = makeBrief(1, "Skeleton Yoga", "dtf_apparel");
        brief.rejectionFeedbackReviewedAt = OffsetDateTime.parse("2026-01-01T00:00:00Z");
        when(designBriefRepository.findById(1L)).thenReturn(brief);

        DesignBriefSummary result = designBriefResolver.rejectDesign(1, "new reason");

        assertNull(brief.rejectionFeedbackReviewedAt);
        assertNull(result.getRejectionFeedbackReviewedAt());
        assertNotNull(result.getRejectedAt());
    }

    @Test
    void testRejectDesign_UnknownBriefReturnsNull() throws GraphQLException {
        when(designBriefRepository.findById(9L)).thenReturn(null);

        assertNull(designBriefResolver.rejectDesign(9, "the lettering is wrong"));
        verify(designBriefRepository, never()).persist(any(DesignBrief.class));
    }

    @Test
    void testRejectDesign_ThrowsAuthenticationRequired_WhenAnonymous() {
        when(securityIdentity.isAnonymous()).thenReturn(true);

        GraphQLException ex = assertThrows(GraphQLException.class,
                () -> designBriefResolver.rejectDesign(1, "the lettering is wrong"));
        assertEquals("Authentication required", ex.getMessage());
    }

    @Test
    void testMarkRejectionFeedbackReviewed_SetsTimestamp() throws GraphQLException {
        DesignBrief brief = makeBrief(1, "Dropped Shirt", "dtf_apparel");
        brief.reviewStatus = "rejected";
        brief.rejectionReason = "the lettering is wrong";
        brief.rejectedAt = OffsetDateTime.parse("2026-03-01T12:00:00Z");
        when(designBriefRepository.findById(1L)).thenReturn(brief);

        DesignBriefSummary result = designBriefResolver.markRejectionFeedbackReviewed(1);

        assertNotNull(brief.rejectionFeedbackReviewedAt);
        assertNotNull(result.getRejectionFeedbackReviewedAt());
        assertEquals(brief.rejectedAt, result.getRejectedAt());
        assertEquals("rejected", result.getReviewStatus());
        verify(designBriefRepository).persist(brief);
    }

    @Test
    void testMarkRejectionFeedbackReviewed_UnknownBriefReturnsNull() throws GraphQLException {
        when(designBriefRepository.findById(9L)).thenReturn(null);

        assertNull(designBriefResolver.markRejectionFeedbackReviewed(9));
        verify(designBriefRepository, never()).persist(any(DesignBrief.class));
    }

    @Test
    void testMarkRejectionFeedbackReviewed_NonRejectedReturnsNull() throws GraphQLException {
        DesignBrief brief = makeBrief(1, "Kept Shirt", "dtf_apparel");
        when(designBriefRepository.findById(1L)).thenReturn(brief);

        assertNull(designBriefResolver.markRejectionFeedbackReviewed(1));
        verify(designBriefRepository, never()).persist(any(DesignBrief.class));
    }

    @Test
    void testMarkRejectionFeedbackReviewed_ThrowsAuthenticationRequired_WhenAnonymous() {
        when(securityIdentity.isAnonymous()).thenReturn(true);

        GraphQLException ex = assertThrows(GraphQLException.class,
                () -> designBriefResolver.markRejectionFeedbackReviewed(1));
        assertEquals("Authentication required", ex.getMessage());
    }

    @Test
    void testGetDesignBriefs_ActiveFilterExcludesRejected() throws GraphQLException {
        DesignBrief brief = makeBrief(1, "Kept Shirt", "dtf_apparel");
        when(designBriefRepository.findWithFilters(
                null, null, null, null, null, null, null, null, null,
                10, 0, DesignBriefOrderBy.CREATED_AT_DESC, null, DesignReviewFilter.ACTIVE))
                .thenReturn(List.of(brief));
        when(designBriefRepository.countWithFilters(
                null, null, null, null, null, null, null, null, null, DesignReviewFilter.ACTIVE))
                .thenReturn(1L);

        DesignBriefConnection result = designBriefResolver.getDesignBriefs(
                null, null, null, null, null, null, null, null, null, null,
                DesignReviewFilter.ACTIVE, 10, 0, DesignBriefOrderBy.CREATED_AT_DESC);

        assertEquals(1, result.getItems().size());
        verify(designBriefRepository).findWithFilters(
                null, null, null, null, null, null, null, null, null,
                10, 0, DesignBriefOrderBy.CREATED_AT_DESC, null, DesignReviewFilter.ACTIVE);
        verify(designBriefRepository, never())
                .findRecentPaginated(anyInt(), anyInt(), any(DesignBriefOrderBy.class));
    }

    @Test
    void testGetDesignBriefs_RejectedFilterReturnsOnlyRejected() throws GraphQLException {
        DesignBrief brief = makeBrief(2, "Dropped Shirt", "dtf_apparel");
        brief.reviewStatus = "rejected";
        brief.rejectionReason = "the lettering is wrong";
        when(designBriefRepository.findWithFilters(
                null, null, null, null, null, null, null, null, null,
                10, 0, DesignBriefOrderBy.CREATED_AT_DESC, null, DesignReviewFilter.REJECTED))
                .thenReturn(List.of(brief));
        when(designBriefRepository.countWithFilters(
                null, null, null, null, null, null, null, null, null, DesignReviewFilter.REJECTED))
                .thenReturn(1L);

        DesignBriefConnection result = designBriefResolver.getDesignBriefs(
                null, null, null, null, null, null, null, null, null, null,
                DesignReviewFilter.REJECTED, 10, 0, DesignBriefOrderBy.CREATED_AT_DESC);

        assertEquals("rejected", result.getItems().get(0).getReviewStatus());
        assertEquals("the lettering is wrong", result.getItems().get(0).getRejectionReason());
        verify(designBriefRepository).findWithFilters(
                null, null, null, null, null, null, null, null, null,
                10, 0, DesignBriefOrderBy.CREATED_AT_DESC, null, DesignReviewFilter.REJECTED);
    }

    @Test
    void testGetDesignBriefs_AllReviewFilterKeepsTheRecentList() throws GraphQLException {
        when(designBriefRepository.findRecentPaginated(10, 0, DesignBriefOrderBy.CREATED_AT_DESC))
                .thenReturn(List.of());
        when(designBriefRepository.countAll()).thenReturn(0L);

        designBriefResolver.getDesignBriefs(
                null, null, null, null, null, null, null, null, null, null,
                DesignReviewFilter.ALL, 10, 0, DesignBriefOrderBy.CREATED_AT_DESC);

        verify(designBriefRepository).findRecentPaginated(10, 0, DesignBriefOrderBy.CREATED_AT_DESC);
        verify(designBriefRepository, never()).findWithFilters(
                any(), any(), any(), any(), any(), any(), any(), any(), any(),
                anyInt(), anyInt(), any(), any(), any());
    }

    @Test
    void testGetDesignBriefs_RejectedUnreviewedFilterIsForwarded() throws GraphQLException {
        DesignBrief brief = makeBrief(3, "Untriaged Shirt", "dtf_apparel");
        brief.reviewStatus = "rejected";
        brief.rejectionReason = "wrong silhouette";
        brief.rejectedAt = OffsetDateTime.parse("2026-03-02T12:00:00Z");
        when(designBriefRepository.findWithFilters(
                null, null, null, null, null, null, null, null, null,
                10, 0, DesignBriefOrderBy.CREATED_AT_DESC, null,
                DesignReviewFilter.REJECTED_UNREVIEWED))
                .thenReturn(List.of(brief));
        when(designBriefRepository.countWithFilters(
                null, null, null, null, null, null, null, null, null,
                DesignReviewFilter.REJECTED_UNREVIEWED))
                .thenReturn(1L);

        DesignBriefConnection result = designBriefResolver.getDesignBriefs(
                null, null, null, null, null, null, null, null, null, null,
                DesignReviewFilter.REJECTED_UNREVIEWED, 10, 0, DesignBriefOrderBy.CREATED_AT_DESC);

        assertEquals(1, result.getItems().size());
        assertNull(result.getItems().get(0).getRejectionFeedbackReviewedAt());
        assertEquals(brief.rejectedAt, result.getItems().get(0).getRejectedAt());
        verify(designBriefRepository).findWithFilters(
                null, null, null, null, null, null, null, null, null,
                10, 0, DesignBriefOrderBy.CREATED_AT_DESC, null,
                DesignReviewFilter.REJECTED_UNREVIEWED);
    }

    @Test
    void testGetDesignBriefs_RejectedReviewedFilterIsForwarded() throws GraphQLException {
        DesignBrief brief = makeBrief(4, "Triaged Shirt", "dtf_apparel");
        brief.reviewStatus = "rejected";
        brief.rejectionReason = "filed as issue";
        brief.rejectedAt = OffsetDateTime.parse("2026-03-02T12:00:00Z");
        brief.rejectionFeedbackReviewedAt = OffsetDateTime.parse("2026-03-03T09:00:00Z");
        when(designBriefRepository.findWithFilters(
                null, null, null, null, null, null, null, null, null,
                10, 0, DesignBriefOrderBy.CREATED_AT_DESC, null,
                DesignReviewFilter.REJECTED_REVIEWED))
                .thenReturn(List.of(brief));
        when(designBriefRepository.countWithFilters(
                null, null, null, null, null, null, null, null, null,
                DesignReviewFilter.REJECTED_REVIEWED))
                .thenReturn(1L);

        DesignBriefConnection result = designBriefResolver.getDesignBriefs(
                null, null, null, null, null, null, null, null, null, null,
                DesignReviewFilter.REJECTED_REVIEWED, 10, 0, DesignBriefOrderBy.CREATED_AT_DESC);

        assertEquals(
                brief.rejectionFeedbackReviewedAt,
                result.getItems().get(0).getRejectionFeedbackReviewedAt());
        verify(designBriefRepository).findWithFilters(
                null, null, null, null, null, null, null, null, null,
                10, 0, DesignBriefOrderBy.CREATED_AT_DESC, null,
                DesignReviewFilter.REJECTED_REVIEWED);
    }
}
