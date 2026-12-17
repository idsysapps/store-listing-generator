package com.trends.resolver;

import com.trends.config.GarmentPreviewColor;
import com.trends.config.ImageStorageConfig;
import com.trends.config.MaterialRecommendationReader;
import com.trends.config.PricingReader;
import com.trends.domain.DesignBrief;
import com.trends.domain.TrendQuery;
import com.trends.domain.TrendScore;
import com.trends.dto.*;
import com.trends.repository.DesignBriefRepository;
import com.trends.repository.TrendQueryRepository;
import io.quarkus.security.identity.SecurityIdentity;
import jakarta.enterprise.context.ApplicationScoped;
import jakarta.inject.Inject;
import org.eclipse.microprofile.graphql.DefaultValue;
import org.eclipse.microprofile.graphql.GraphQLApi;
import org.eclipse.microprofile.graphql.GraphQLException;
import org.eclipse.microprofile.graphql.Query;
import org.jboss.logging.Logger;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Comparator;
import java.util.List;
import java.util.Map;
import java.util.stream.Collectors;

@GraphQLApi
@ApplicationScoped
public class TrendQueryResolver {

    private static final Logger LOG = Logger.getLogger(TrendQueryResolver.class);

    @Inject
    TrendQueryRepository trendQueryRepository;

    @Inject
    DesignBriefRepository designBriefRepository;

    @Inject
    ImageStorageConfig imageStorageConfig;

    @Inject
    MaterialRecommendationReader materialRecommendationReader;

    @Inject
    GarmentPreviewColor garmentPreviewColor;

    @Inject
    PricingReader pricingReader;

    @Inject
    SecurityIdentity securityIdentity;

    @Query("trendQueries")
    public TrendQueryConnection getTrendQueries(int limit, @DefaultValue("0") int offset) throws GraphQLException {
        requireAuthentication();
        LOG.debugf("Fetching trend queries: limit=%d, offset=%d", limit, offset);

        List<TrendQuery> queries = trendQueryRepository.findPaginated(limit, offset);
        long totalCount = trendQueryRepository.countAll();

        List<TrendQueryEdge> edges = queries.stream()
                .map(q -> new TrendQueryEdge(q, trendQueryRepository.encodeCursor(q.id)))
                .collect(Collectors.toList());

        PageInfo pageInfo = new PageInfo(
                offset + limit < totalCount,
                offset > 0,
                (int) totalCount
        );

        return new TrendQueryConnection(edges, pageInfo);
    }

    @Query("trendSummary")
    public TrendSummary getTrendSummary(String query) throws GraphQLException {
        requireAuthentication();
        LOG.debugf("Fetching trend summary for query: %s", query);

        TrendQuery trendQuery = trendQueryRepository.findByQuery(query);
        if (trendQuery == null) {
            return null;
        }

        List<TrendScore> latestScores = trendQueryRepository.findLatestScoresByQueryId(trendQuery.id, 10);

        if (latestScores.isEmpty()) {
            return new TrendSummary(query, 0L, 0L, List.of(), null);
        }

        TrendScore latest = latestScores.get(0);
        Long velocity = latest.delta != null ? latest.delta : 0L;
        String source = latest.source != null ? latest.source : "google";

        Map<String, Long> regionScores = latestScores.stream()
                .collect(Collectors.groupingBy(
                        ts -> ts.region != null ? ts.region : "Unknown",
                        Collectors.collectingAndThen(
                                Collectors.maxBy(Comparator.comparingLong(ts -> ts.score != null ? ts.score : 0L)),
                                opt -> opt.map(ts -> ts.score).orElse(0L)
                        )
                ));

        List<RegionScore> topRegions = regionScores.entrySet().stream()
                .sorted(Map.Entry.<String, Long>comparingByValue().reversed())
                .limit(5)
                .map(e -> new RegionScore(e.getKey(), e.getValue()))
                .collect(Collectors.toList());

        String seedKeyword = trendQuery.seedKeyword;

        List<DesignBriefSummary> briefs = designBriefRepository.findBySeedKeyword(seedKeyword)
                .stream()
                .map(this::toDesignBriefSummary)
                .collect(Collectors.toList());

        return new TrendSummary(query, seedKeyword, latest.score, velocity, topRegions, source, null, briefs);
    }

    @Query("topTrends")
    public List<TrendSummary> getTopTrends(
            int limit, @DefaultValue("false") boolean hasDesignBriefs) throws GraphQLException {
        requireAuthentication();
        LOG.debugf("Fetching top trends: limit=%d, hasDesignBriefs=%s", (Object) limit, hasDesignBriefs);

        Map<String, Long> maxScoresBySource = trendQueryRepository.findMaxScoreBySource();

        int fetchLimit = hasDesignBriefs ? limit * 5 : limit;
        List<TrendQuery> topQueries = trendQueryRepository.findTopByLatestScore(fetchLimit);
        List<TrendSummary> summaries = new ArrayList<>();

        for (TrendQuery tq : topQueries) {
            if (summaries.size() >= limit) {
                break;
            }
            TrendSummary summary = getTrendSummary(tq.query);
            if (summary != null) {
                if (hasDesignBriefs && summary.getDesignBriefs().isEmpty()) {
                    continue;
                }
                Long maxForSource = maxScoresBySource.getOrDefault(
                        summary.getSource(), summary.getLatestScore());
                if (maxForSource > 0 && summary.getLatestScore() != null) {
                    summary.setNormalizedScore(
                            (int) (summary.getLatestScore() * 100 / maxForSource));
                }
                summaries.add(summary);
            }
        }

        return summaries;
    }

    @Query("trendHistory")
    public List<TrendScore> getTrendHistory(String query, int days) throws GraphQLException {
        requireAuthentication();
        LOG.debugf("Fetching trend history: query=%s, days=%d", query, days);
        return trendQueryRepository.findScoresByQuery(query, days);
    }

    public List<TrendScore> getScores(TrendQuery trendQuery, int limit, int offset) {
        if (trendQuery == null || trendQuery.id == null) {
            return List.of();
        }
        return trendQueryRepository.findScoresByQueryId(trendQuery.id, limit, offset);
    }

    private void requireAuthentication() throws GraphQLException {
        if (securityIdentity == null || securityIdentity.isAnonymous()) {
            throw new GraphQLException("Authentication required");
        }
    }

    private DesignBriefSummary toDesignBriefSummary(DesignBrief brief) {
        List<String> products = brief.specificProducts != null
                ? Arrays.asList(brief.specificProducts)
                : List.of();

        List<String> sourceSeeds = brief.sources != null
                ? brief.sources.stream()
                        .map(s -> s.activeSeed.query)
                        .collect(Collectors.toList())
                : List.of();

        DesignBriefSummary summary = new DesignBriefSummary(
                brief.id, brief.concept, brief.productType,
                products, brief.audience, brief.visualStyle,
                brief.confidence, brief.reasoning, brief.llmModel,
                brief.batchId, brief.createdAt, sourceSeeds,
                brief.imageKeyRaw, brief.imageKeyTransparent);
        summary.setImageUrl(imageStorageConfig.buildUrl(brief.imageKeyRaw));
        summary.setImageTransparentUrl(imageStorageConfig.buildUrl(brief.imageKeyTransparent));
        summary.setListingDescription(brief.listingDescription);
        summary.setSilhouette(brief.silhouette);
        summary.setImageStatus(brief.imageStatus);
        summary.setImageError(brief.imageError);
        summary.setReviewStatus(brief.reviewStatus);
        summary.setRejectionReason(brief.rejectionReason);
        summary.setRejectedAt(brief.rejectedAt);
        summary.setRejectionFeedbackReviewedAt(brief.rejectionFeedbackReviewedAt);
        summary.setRecommendedMaterials(
                materialRecommendationReader.read(brief.recommendedMaterials));
        summary.setPreviewBackgroundColor(
                garmentPreviewColor.forMaterials(summary.getRecommendedMaterials()));
        summary.setPricing(pricingReader.read(brief.pricing));
        return summary;
    }
}
