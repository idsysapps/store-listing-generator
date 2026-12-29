package com.trends.dto;

import java.util.List;

public class GuidingTrendConnection {
    private List<GuidingTrendSummary> items;
    private PageInfo pageInfo;

    public GuidingTrendConnection() {}

    public GuidingTrendConnection(List<GuidingTrendSummary> items, PageInfo pageInfo) {
        this.items = items;
        this.pageInfo = pageInfo;
    }

    public List<GuidingTrendSummary> getItems() { return items; }
    public PageInfo getPageInfo() { return pageInfo; }
}
