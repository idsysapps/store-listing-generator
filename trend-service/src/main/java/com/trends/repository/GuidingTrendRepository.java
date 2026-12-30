package com.trends.repository;

import com.trends.domain.GuidingTrend;
import io.quarkus.hibernate.orm.panache.PanacheRepository;
import jakarta.enterprise.context.ApplicationScoped;

import java.util.List;

@ApplicationScoped
public class GuidingTrendRepository implements PanacheRepository<GuidingTrend> {

    public List<GuidingTrend> findCandidates(boolean includeRetired) {
        return includeRetired ? listAll() : list("retiredAt IS NULL");
    }
}
